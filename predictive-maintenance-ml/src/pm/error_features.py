"""Error aggregates aligned to the base grid, using rolling sums per error type and totals."""
import pandas as pd
from typing import Iterable


def error_aggregates(errors: pd.DataFrame, base_grid: pd.DataFrame, windows: Iterable[int]) -> pd.DataFrame:
    if errors.empty:
        out = base_grid[["machineid", "datetime"]].copy()
        for w in windows:
            out[f"err_total_w{w}"] = 0
        return out

    errs = errors.sort_values(["machineid", "datetime"]).copy()
    onehot = pd.get_dummies(errs.set_index("datetime")["errorid"], prefix="err")
    onehot["machineid"] = errs.set_index("datetime")["machineid"]

    frames = []
    for mid, g in onehot.groupby("machineid", observed=True):
        g = g.drop(columns=["machineid"]).groupby(level=0).sum()
        base_times = base_grid.loc[base_grid["machineid"] == mid, ["datetime"]].set_index("datetime")
        g = g.reindex(base_times.index, fill_value=0)
        out = pd.DataFrame(index=base_times.index)
        totals = g.sum(axis=1).rename("err_total")
        for w in windows:
            win = f"{w}H"
            out[f"err_total_w{w}"] = totals.rolling(win, closed="left").sum()
            for col in g.columns:
                out[f"{col}_w{w}"] = g[col].rolling(win, closed="left").sum()
        out["machineid"] = mid
        frames.append(out.reset_index())
    return pd.concat(frames, ignore_index=True)