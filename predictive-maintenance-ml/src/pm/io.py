"""I/O helpers to read raw CSV files from data/raw.
All columns are normalized to lowercase for consistency.
"""
from pathlib import Path
import pandas as pd
from .config import paths

RAW = paths.raw_dir


def _read_csv(name: str, parse_datetime: bool) -> pd.DataFrame:
    path = RAW / name
    if parse_datetime:
        df = pd.read_csv(path, parse_dates=["datetime"])  # expects "datetime" column
    else:
        df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    return df


def read_telemetry() -> pd.DataFrame:
    return _read_csv("PdM_telemetry.csv", parse_datetime=True)


def read_errors() -> pd.DataFrame:
    return _read_csv("PdM_errors.csv", parse_datetime=True)


def read_failures() -> pd.DataFrame:
    return _read_csv("PdM_failures.csv", parse_datetime=True)


def read_maint() -> pd.DataFrame:
    return _read_csv("PdM_maint.csv", parse_datetime=True)


def read_machines() -> pd.DataFrame:
    return _read_csv("PdM_machines.csv", parse_datetime=False)