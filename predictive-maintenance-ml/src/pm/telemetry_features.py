"""Telemetry feature engineering: base grid + causal rolling statistics."""
import pandas as pd
from typing import Iterable

TELEMETRY_COLS = ["volt", "rotate", "pressure", "vibration"]


def resample_base_grid(telemetry: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Create a complete (machine, datetime) grid at the given frequency."""
    telemetry = telemetry.sort_values(["machineid", "datetime"]).copy()
    frames = []
    for mid, g in telemetry.groupby("machineid", observed=True):
        g = g.set_index("datetime").asfreq(freq)
        g["machineid"] = mid
        frames.append(g.reset_index())
    base = pd.concat(frames, ignore_index=True)
    return base


def rolling_telemetry_features(telemetry: pd.DataFrame, windows: Iterable[int]) -> pd.DataFrame:
    """Compute rolling mean/std/min/max per machine for telemetry columns.
    Uses closed='left' so only past information is used (no leakage).
    """
    telemetry = telemetry.sort_values(["machineid", "datetime"]).copy()
    out_frames = []
    for mid, g in telemetry.groupby("machineid", observed=True):
        g = g.set_index("datetime")
        for w in windows:
            roll = g[TELEMETRY_COLS].rolling(f"{w}H", closed="left").agg(["mean", "std", "min", "max"])  # type: ignore
            roll.columns = [f"{c}_{stat}_w{w}" for c, stat in roll.columns]
            roll["machineid"] = mid
            roll = roll.reset_index()
            out_frames.append(roll)
    out = pd.concat(out_frames, ignore_index=True)
    return out