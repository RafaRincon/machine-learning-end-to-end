"""Calendar and cyclic time features — stateless and safe for online use."""
import pandas as pd
import numpy as np


def add_datetime_features(df: pd.DataFrame, ts_col: str = "datetime") -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out[ts_col])
    out["year"] = dt.dt.year
    out["month"] = dt.dt.month
    out["day"] = dt.dt.day
    out["dayofweek"] = dt.dt.dayofweek
    out["hour"] = dt.dt.hour
    out["is_weekend"] = out["dayofweek"].isin([5, 6]).astype(int)
    # cyclic encodings
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    return out