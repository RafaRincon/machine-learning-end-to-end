# scripts/audit_raw.py
from pathlib import Path
import json
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/reports"); OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "telemetry": RAW / "PdM_telemetry.csv",
    "errors": RAW / "PdM_errors.csv",
    "failures": RAW / "PdM_failures.csv",
    "maint": RAW / "PdM_maint.csv",
    "machines": RAW / "PdM_machines.csv",
}

PARSE_DATES = {"telemetry", "errors", "failures", "maint"}

def load(name, path):
    parse_dates = ["datetime"] if name in PARSE_DATES else None
    df = pd.read_csv(path, parse_dates=parse_dates)
    df.columns = [c.lower() for c in df.columns]
    return df

dfs = {n: load(n, p) for n, p in FILES.items()}

# 1) Nulls & dtypes
nulls = []
for name, df in dfs.items():
    for col in df.columns:
        nulls.append({
            "table": name,
            "column": col,
            "dtype": str(df[col].dtype),
            "rows": len(df),
            "missing": int(df[col].isna().sum()),
            "missing_pct": round(100 * df[col].isna().mean(), 4),
        })
pd.DataFrame(nulls).to_csv(OUT / "nulls_dtypes.csv", index=False)

# 2) Suggested categoricals (object with low cardinality)
sug = []
for name, df in dfs.items():
    for col in df.columns:
        if df[col].dtype == "object":
            nunique = df[col].nunique(dropna=True)
            if nunique <= max(100, 0.05 * len(df)):  # heuristic
                sug.append({"table": name, "column": col, "n_unique": int(nunique)})
pd.DataFrame(sug).to_csv(OUT / "suggested_categoricals.csv", index=False)

# 3) Duplicate checks on keys
def dup_report(df, keys):
    dups = df.duplicated(subset=keys, keep=False)
    return {
        "key": ",".join(keys),
        "n_rows": int(len(df)),
        "n_dup_rows_in_keys": int(dups.sum()),
    }

dup = {
    "telemetry": dup_report(dfs["telemetry"], ["machineid","datetime"]),
    "errors":    dup_report(dfs["errors"],    ["machineid","datetime","errorid"]),
    "failures":  dup_report(dfs["failures"],  ["machineid","datetime","failure"]),
    "maint":     dup_report(dfs["maint"],     ["machineid","datetime","comp"]),
    "machines":  dup_report(dfs["machines"],  ["machineid"]),
}
with open(OUT / "duplicates.json", "w") as f:
    json.dump(dup, f, indent=2)

# 4) Date spans per table
spans = []
for name, df in dfs.items():
    if "datetime" in df.columns:
        spans.append({
            "table": name,
            "min_datetime": str(df["datetime"].min()),
            "max_datetime": str(df["datetime"].max()),
            "rows": int(len(df)),
        })
    else:
        spans.append({"table": name, "min_datetime": None, "max_datetime": None, "rows": int(len(df))})
pd.DataFrame(spans).to_csv(OUT / "date_spans.csv", index=False)

# 5) Category cardinalities (for domain justification)
cats = []
for name, df in dfs.items():
    for col in df.columns:
        if df[col].dtype == "object" and col != "datetime":
            cats.append({"table": name, "column": col, "n_unique": int(df[col].nunique(dropna=True))})
pd.DataFrame(cats).to_csv(OUT / "category_cardinalities.csv", index=False)

print("Audit complete. Reports in data/reports/")