"""Preprocessing & data quality checks for PdM tables.
This step coerces types, handles missing values, and validates simple domains.
A JSON summary is written to data/reports/preprocess_summary.json
"""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd

REPORTS = Path("data/reports")
REPORTS.mkdir(parents=True, exist_ok=True)

ALLOWED_ERRORS = {"error1", "error2", "error3", "error4", "error5"}
ALLOWED_COMPS = {"comp1", "comp2", "comp3", "comp4"}


def _coerce_types(dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {}
    for name, df in dfs.items():
        d = df.copy()
        d.columns = [c.lower() for c in d.columns]
        if "datetime" in d.columns:
            d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
        if "machineid" in d.columns:
            d["machineid"] = pd.to_numeric(d["machineid"], errors="coerce").astype("Int64")
        if name == "machines":
            if "age" in d.columns:
                d["age"] = pd.to_numeric(d["age"], errors="coerce")
            if "model" in d.columns:
                d["model"] = d["model"].astype("string").fillna("(missing)").astype("category")
        if name == "errors" and "errorid" in d.columns:
            d["errorid"] = d["errorid"].astype("string").fillna("(missing)").astype("category")
        if name == "maint" and "comp" in d.columns:
            d["comp"] = d["comp"].astype("string").fillna("(missing)").astype("category")
        if name == "failures" and "failure" in d.columns:
            d["failure"] = d["failure"].astype("string").fillna("(missing)").astype("category")
        out[name] = d
    return out


def _validate_domains(dfs: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    warnings: dict[str, list[str]] = {}
    if "errors" in dfs and "errorid" in dfs["errors"].columns:
        bad = set(dfs["errors"]["errorid"].dropna().unique()) - ALLOWED_ERRORS - {"(missing)"}
        if bad:
            warnings["errors.errorid_unexpected"] = sorted(map(str, bad))
    if "maint" in dfs and "comp" in dfs["maint"].columns:
        bad = set(dfs["maint"]["comp"].dropna().unique()) - ALLOWED_COMPS - {"(missing)"}
        if bad:
            warnings["maint.comp_unexpected"] = sorted(map(str, bad))
    return warnings


def _impute(dfs: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict]:
    summary: dict[str, int] = {}
    # Telemetry numeric columns
    if "telemetry" in dfs:
        tel = dfs["telemetry"].copy()
        for col in ["volt", "rotate", "pressure", "vibration"]:
            if col in tel.columns:
                n_before = int(tel[col].isna().sum())
                tel[col] = tel.groupby("machineid")[col].ffill().bfill()
                median = tel[col].median()
                tel[col] = tel[col].fillna(median)
                summary[f"telemetry.{col}.imputed"] = n_before
        dfs["telemetry"] = tel
    # Machines age
    if "machines" in dfs and "age" in dfs["machines"].columns:
        m = dfs["machines"].copy()
        n_before = int(m["age"].isna().sum())
        m["age"] = m["age"].fillna(m["age"].median())
        summary["machines.age.imputed"] = n_before
        dfs["machines"] = m
    return dfs, summary


def run_preprocess(dfs: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict]:
    dfs = _coerce_types(dfs)
    warnings = _validate_domains(dfs)
    dfs, impute_summary = _impute(dfs)

    report = {"domain_warnings": warnings, "imputations": impute_summary}
    (REPORTS / "preprocess_summary.json").write_text(json.dumps(report, indent=2))
    return dfs, report