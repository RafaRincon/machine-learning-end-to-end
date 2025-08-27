"""Binary labeling: y=1 if a failure occurs in [t+lead, t+lead+horizon)."""
import pandas as pd
from .config import cfg


def build_labels(base_grid: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    base = base_grid.sort_values(["machineid", "datetime"]).copy()
    fails = failures.sort_values(["machineid", "datetime"]).copy()

    frames = []
    for mid, g in base.groupby("machineid", observed=True):
        g = g.copy()
        f = fails[fails["machineid"] == mid][["datetime"]].sort_values("datetime").rename(columns={"datetime": "next_failure"})
        g = pd.merge_asof(
            g.sort_values("datetime"),
            f.sort_values("next_failure"),
            left_on="datetime",
            right_on="next_failure",
            direction="forward",
        )
        delta_h = (g["next_failure"] - g["datetime"]).dt.total_seconds() / 3600.0
        g["y"] = ((delta_h >= cfg.lead_hours) & (delta_h < cfg.lead_hours + cfg.horizon_hours)).astype(int)
        g["is_blackout"] = (delta_h >= 0) & (delta_h < cfg.lead_hours)
        frames.append(g[["machineid", "datetime", "y", "is_blackout"]])

    return pd.concat(frames, ignore_index=True)