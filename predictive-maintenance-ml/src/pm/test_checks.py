from pathlib import Path
import pandas as pd

RAW = Path("data/raw")

def test_keys_unique():
    tel = pd.read_csv(RAW/"PdM_telemetry.csv", parse_dates=["datetime"])
    assert not tel.duplicated(subset=["machineID","datetime"]).any()

    err = pd.read_csv(RAW/"PdM_errors.csv", parse_dates=["datetime"])
    assert not err.duplicated(subset=["machineID","datetime","errorID"]).any()

    fail = pd.read_csv(RAW/"PdM_failures.csv", parse_dates=["datetime"])
    assert not fail.duplicated(subset=["machineID","datetime","failure"]).any()

    mnt = pd.read_csv(RAW/"PdM_maint.csv", parse_dates=["datetime"])
    assert not mnt.duplicated(subset=["machineID","datetime","comp"]).any()

    mac = pd.read_csv(RAW/"PdM_machines.csv")
    assert not mac.duplicated(subset=["machineID"]).any()

def test_datetimes_parsed():
    for f in ["PdM_telemetry.csv","PdM_errors.csv","PdM_failures.csv","PdM_maint.csv"]:
        df = pd.read_csv(RAW/f, parse_dates=["datetime"])
        assert str(df["datetime"].dtype).startswith("datetime64")

def test_expected_columns_exist():
    tel = pd.read_csv(RAW/"PdM_telemetry.csv", parse_dates=["datetime"])
    for c in ["volt","rotate","pressure","vibration"]:
        assert c in tel.columns