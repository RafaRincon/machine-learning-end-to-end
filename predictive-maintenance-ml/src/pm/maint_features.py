"""Maintenance aggregates: proactive/reactive counts and time since last maintenance."""
from __future__ import annotations
import pandas as pd
from typing import Iterable


def _tag_reactive(maint: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    m = maint.copy()
    m["comp"] = m["comp"].astype(str)
    f = failures.copy().rename(columns={"failure": "comp"})
    f["comp"] = f["comp"].astype(str)
    key = ["machineid", "datetime", "comp"]
    fkey = f[key].drop_duplicates().assign(_flag=1)
    m = m.merge(fkey, on=key, how="left")
    m["is_reactive"] = m["_flag"].fillna(0).astype(int)
    m["is_proactive"] = 1 - m["is_reactive"]
    m = m.drop(columns=["_flag"], errors="ignore")
    return m


def maint_aggregates(maint: pd.DataFrame, failures: pd.DataFrame, base_grid: pd.DataFrame,
                     windows: Iterable[int] = (24, 168, 720)) -> pd.DataFrame:
    if maint.empty:
        out = base_grid[["machineid", "datetime"]].copy()
        for w in windows:
            out[f"maint_total_w{w}"] = 0
            out[f"maint_reactive_w{w}"] = 0
            out[f"maint_proactive_w{w}"] = 0
        out["hrs_since_maint"] = pd.NA
        return out

    m = _tag_reactive(maint, failures).sort_values(["machineid", "datetime"]).copy()
    frames = []
    for mid, g in m.groupby("machineid", observed=True):
        g = g.set_index("datetime")
        events = pd.DataFrame(index=g.index)
        events["total"] = 1
        events["reactive"] = g["is_reactive"].astype(int)
        events["proactive"] = g["is_proactive"].astype(int)

        base_times = base_grid.loc[base_grid["machineid"] == mid, ["datetime"]].set_index("datetime")
        events = events.groupby(level=0).sum().reindex(base_times.index, fill_value=0)

        out = pd.DataFrame(index=base_times.index)
        for w in windows:
            win = f"{w}H"
            out[f"maint_total_w{w}"] = events["total"].rolling(win, closed="left").sum()
            out[f"maint_reactive_w{w}"] = events["reactive"].rolling(win, closed="left").sum()
            out[f"maint_proactive_w{w}"] = events["proactive"].rolling(win, closed="left").sum()

        # time since last maintenance
        last_time = None
        hrs_since = []
        for t in out.index:
            if events.loc[t, "total"] > 0:
                last_time = t
            if last_time is None:
                hrs_since.append(pd.NA)
            else:
                hrs_since.append((t - last_time).total_seconds() / 3600.0)
        out["hrs_since_maint"] = hrs_since
        out["machineid"] = mid
        frames.append(out.reset_index())

    return pd.concat(frames, ignore_index=True)