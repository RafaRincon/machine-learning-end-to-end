from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

from .config import cfg, paths
from .io import read_telemetry, read_errors, read_failures, read_machines, read_maint
from .preprocess import run_preprocess
from .telemetry_features import resample_base_grid, rolling_telemetry_features
from .error_features import error_aggregates
from .maint_features import maint_aggregates
from .datetime_features import add_datetime_features
from .labeling import build_labels
import os


REPORTS_DIR = Path("data/reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _load_raw() -> dict[str, pd.DataFrame]:
    tel = read_telemetry()
    errs = read_errors()
    fails = read_failures()
    maint = read_maint()
    meta = read_machines()
    return {"telemetry": tel, "errors": errs, "failures": fails, "maint": maint, "machines": meta}


def build_processed_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 1) Load and preprocess/DQ
    raw = _load_raw()
    dfs, report = run_preprocess(raw)

    tel = dfs["telemetry"]
    errs = dfs["errors"]
    fails = dfs["failures"]
    maint = dfs["maint"]
    meta = dfs["machines"]

    # 2) Base grid and feature tables
    base = resample_base_grid(tel, cfg.freq)

    LIGHT_MODE = os.getenv("LIGHT_MODE", "0") == "1"
    if LIGHT_MODE and "datetime" in base.columns:
        import pandas as pd
        # intenta con 90 días y amplía si hay muy pocas filas
        target_min_rows = 10_000  # ajusta a tu realidad
        days = 90
        max_ts = pd.to_datetime(base["datetime"]).max()
        while True:
            cutoff = max_ts - pd.Timedelta(days=days)
            filtered = base[base["datetime"] >= cutoff]
            if len(filtered) >= target_min_rows or days >= 365:
                before = len(base)
                base = filtered.copy()
                print(f"[dataset] LIGHT_MODE on: kept ~last {days} days "
                    f"({len(base)}/{before} rows)")
                break
            days *= 2 

    tel_feats = rolling_telemetry_features(tel, cfg.telemetry_windows)
    err_feats = error_aggregates(errs, base, cfg.error_windows)
    mnt_feats = maint_aggregates(maint, fails, base)

    # 3) Join features on (machineid, datetime)
    features = (
        base.merge(tel_feats, on=["machineid", "datetime"], how="left")
            .merge(err_feats, on=["machineid", "datetime"], how="left")
            .merge(mnt_feats, on=["machineid", "datetime"], how="left")
            .merge(meta, on="machineid", how="left")
    )

    # 4) Datetime features & fill NaNs created by rolling/alignment
    features = add_datetime_features(features, ts_col="datetime")

    # Numeric NaNs from rollings/alignments → 0 (no signal yet)
    num_cols = [c for c in features.columns if pd.api.types.is_numeric_dtype(features[c])]
    features[num_cols] = features[num_cols].fillna(0)

    if "hrs_since_maint" in features.columns:
        features["hrs_since_maint"] = pd.to_numeric(features["hrs_since_maint"], errors="coerce")

    # Fill numeric NaNs caused by rolling/alignment
    num_cols = [c for c in features.columns if pd.api.types.is_numeric_dtype(features[c])]
    features[num_cols] = features[num_cols].fillna(0.0)   # 0 = no signal yet / no maintenance yet

    # 5) Labels
    labels = build_labels(base, fails)
    df = features.merge(labels, on=["machineid", "datetime"], how="left")
    df["y"] = df["y"].fillna(0).astype(int)

    # Drop blackout rows if present
    if "is_blackout" in df.columns:
        df = df[df["is_blackout"] == False].drop(columns=["is_blackout"])  # noqa: E712

    # 6) Persist a tiny build report for traceability
    build_report = {
        "rows_total": int(len(df)),
        "rows_pos": int(df["y"].sum()),
        "pos_rate": float(df["y"].mean()),
        "telemetry_windows": list(cfg.telemetry_windows),
        "error_windows": list(cfg.error_windows),
        "maint_windows": [24, 168, 720],
    }
    (REPORTS_DIR / "dataset_build.json").write_text(json.dumps(build_report, indent=2))

    return df, features, labels


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("datetime").reset_index(drop=True)

    n = len(df)
    if n < 100:  # tune this safety threshold as you wish
        raise RuntimeError(
            f"[dataset] Not enough rows to split after filtering/windowing: n={n}. "
            f"Increase LIGHT_DAYS or disable LIGHT_MODE."
        )

    # default 60/20/20 over whatever is available
    i1 = int(n * 0.6)
    i2 = int(n * 0.8)

    train = df.iloc[:i1].copy()
    valid = df.iloc[i1:i2].copy()
    test  = df.iloc[i2:].copy()

    # Guarantee non-empty splits; re-balance if needed
    def _rebalance_non_empty(train, valid, test):
        parts = [("train", train), ("valid", valid), ("test", test)]
        empty = [name for name, d in parts if len(d) == 0]
        if not empty:
            return train, valid, test  # already ok

        # fallback: 80/10/10 over the full df
        n2 = len(df)
        i1b = max(1, int(n2 * 0.8))
        i2b = max(i1b + 1, int(n2 * 0.9))
        t2  = df.iloc[:i1b].copy()
        v2  = df.iloc[i1b:i2b].copy()
        s2  = df.iloc[i2b:].copy()

        # final check
        if len(t2) == 0 or len(v2) == 0 or len(s2) == 0:
            raise RuntimeError(
                f"[dataset] Split still empty after fallback (n={n2}). "
                "Increase LIGHT_DAYS or disable LIGHT_MODE."
            )
        return t2, v2, s2

    train, valid, test = _rebalance_non_empty(train, valid, test)
    # df = df.sort_values("datetime")
    # train = df[df["datetime"] <= cfg.train_end]
    # valid = df[(df["datetime"] > cfg.train_end) & (df["datetime"] <= cfg.valid_end)]
    # test = df[df["datetime"] > cfg.valid_end]

    return train, valid, test


def save_processed(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> None:
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(paths.processed_dir / "train.parquet", index=False, engine="pyarrow")
    valid.to_parquet(paths.processed_dir / "valid.parquet", index=False, engine="pyarrow")
    test.to_parquet(paths.processed_dir / "test.parquet", index=False, engine="pyarrow")


def main():
    print("[dataset] Building processed tables...")
    df, _, _ = build_processed_tables()
    print("[dataset] Temporal split and save...")
    tr, va, te = temporal_split(df)
    save_processed(tr, va, te)
    print("[dataset] Done.")


if __name__ == "__main__":
    main()