from __future__ import annotations

from pathlib import Path
import argparse
import json
import pandas as pd

from .preprocess import run_preprocess


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the five PdM CSVs from a raw folder."""
    raw_dir = Path(raw_dir)
    dfs = {
        "telemetry": pd.read_csv(raw_dir / "PdM_telemetry.csv", parse_dates=["datetime"]),
        "errors":    pd.read_csv(raw_dir / "PdM_errors.csv",    parse_dates=["datetime"]),
        "failures":  pd.read_csv(raw_dir / "PdM_failures.csv",  parse_dates=["datetime"]),
        "maint":     pd.read_csv(raw_dir / "PdM_maint.csv",     parse_dates=["datetime"]),
        "machines":  pd.read_csv(raw_dir / "PdM_machines.csv"),
    }
    # Normalize column case early for consistency
    for k in dfs:
        dfs[k].columns = [c.lower() for c in dfs[k].columns]
    return dfs


def main():
    parser = argparse.ArgumentParser(description="Run preprocessing/DQ audit for PdM raw CSVs.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="Folder containing PdM_*.csv files")
    parser.add_argument("--reports", type=Path, default=Path("data/reports"), help="Folder to store JSON/CSV reports")
    args = parser.parse_args()

    # Ensure reports folder exists (run_preprocess also writes its JSON there)
    args.reports.mkdir(parents=True, exist_ok=True)

    dfs = load_raw(args.raw)
    dfs, report = run_preprocess(dfs)  # writes data/reports/preprocess_summary.json

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()