# FastAPI inference service for the Predictive Maintenance model.
# - Loads models/latest/model.pkl and threshold from models/latest/metrics.json (or THRESHOLD env).
# - Exposes /predict, /health, /metrics, /model/schema, /feedback.
# - Autocompletes missing numeric columns with 0 and missing categoricals with "(missing)".
# - Logs each prediction to data/online/predictions.parquet for online evaluation.

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, ConfigDict
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

# ---------- Config & model loading ----------
LATEST_DIR = Path("models/latest")
MODEL_PATH = LATEST_DIR / "model.pkl"
METRICS_PATH = LATEST_DIR / "metrics.json"

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model file not found at {MODEL_PATH}. Train first and promote to latest.")

model = joblib.load(MODEL_PATH)

# Load threshold from metrics (fallback 0.5), allow override by env THRESHOLD
_default_thr = 0.5
if METRICS_PATH.exists():
    try:
        _m = json.loads(METRICS_PATH.read_text())
        _default_thr = float(_m.get("best_threshold", _default_thr))
    except Exception:
        pass
THRESHOLD = float(os.environ.get("THRESHOLD", _default_thr))

# Try to introspect required feature names from the ColumnTransformer inside the pipeline
try:
    pre = model.named_steps["pre"]
    # numeric list as configured during training
    numeric_names: List[str] = list(pre.transformers_[0][2])
    # categorical names were trained on ["model"] in our pipeline
    cat_in_pre = pre.named_transformers_.get("cat", None)
    if cat_in_pre is not None and hasattr(cat_in_pre, "feature_names_in_"):
        categorical_names: List[str] = list(cat_in_pre.feature_names_in_)
    else:
        categorical_names = ["model"]
    REQUIRED_FEATURES = numeric_names + categorical_names
except Exception:
    # Fallback: require only a minimal set if preprocessor not found
    numeric_names = ["volt", "rotate", "pressure", "vibration", "age"]  # adjust if needed
    categorical_names = ["model"]
    REQUIRED_FEATURES = numeric_names + categorical_names

MODEL_VERSION = os.environ.get("MODEL_VERSION", "latest")

# ---------- Prometheus metrics ----------
APP = FastAPI(title="PdM Inference API", version="1.0")

REQS = Counter("pdm_requests_total", "Total requests", ["endpoint"])
LAT = Histogram("pdm_latency_seconds", "Request latency (s) per endpoint", ["endpoint"])

# ---------- Logging (predictions & feedback) ----------
ONLINE_DIR = Path("data/online")
ONLINE_DIR.mkdir(parents=True, exist_ok=True)
PRED_LOG = ONLINE_DIR / "predictions.parquet"
FDBK_LOG = ONLINE_DIR / "feedback.parquet"

def append_parquet(path: Path, row: Dict[str, Any]) -> None:
    """Append a single-row dict to a parquet file (create if missing)."""
    df = pd.DataFrame([row])
    if path.exists():
        base = pd.read_parquet(path)
        out = pd.concat([base, df], ignore_index=True)
    else:
        out = df
    out.to_parquet(path, index=False)

# ---------- Schemas ----------
class PredictPayload(BaseModel):

    """Flexible payload; unknown keys are allowed to ease evolution.
    At minimum, must contain all REQUIRED_FEATURES (but we will fill missing ones).
    """ 
    # allow extra/unknown fields to pass through
    model_config = ConfigDict(extra='allow')

    machineid: Optional[int] = Field(None, description="Machine identifier (for logging)")

class FeedbackPayload(BaseModel):
    machineid: int
    event_time: str  # ISO 8601 UTC string
    y_true: int = Field(..., ge=0, le=1)

# ---------- Helpers ----------
def build_input_frame(payload: Dict[str, Any]) -> pd.DataFrame:
    """Build a single-row DataFrame containing all features the model expects.
    Missing numeric -> 0.0; missing categorical -> '(missing)'.
    Extra keys are ignored by the ColumnTransformer (remainder='drop').
    """
    row: Dict[str, Any] = {}

    # Start with user payload
    row.update(payload)

    # Ensure all required numeric features exist
    for col in numeric_names:
        val = row.get(col, None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            row[col] = 0.0

    # Ensure all required categoricals exist
    for col in categorical_names:
        val = row.get(col, None)
        if val is None or (isinstance(val, str) and not val.strip()):
            row[col] = "(missing)"

    # Build DataFrame. Column order does not matter; ColumnTransformer selects by name.
    df = pd.DataFrame([row])
    return df

# ---------- Endpoints ----------
@APP.get("/health")
def health() -> Dict[str, Any]:
    REQS.labels("/health").inc()
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "threshold": THRESHOLD,
        "required_features": REQUIRED_FEATURES,
    }

@APP.get("/model/schema")
def model_schema() -> Dict[str, Any]:
    """Expose the expected input feature names for clients / validation."""
    REQS.labels("/model/schema").inc()
    return {
        "numeric_features": numeric_names,
        "categorical_features": categorical_names,
        "all_required": REQUIRED_FEATURES,
    }

@APP.post("/predict")
def predict(body: PredictPayload) -> Dict[str, Any]:
    start = time.time()
    REQS.labels("/predict").inc()

    payload = body.dict()
    machineid = payload.get("machineid")

    # Build input frame and predict
    X = build_input_frame(payload)
    try:
        proba = float(model.predict_proba(X)[:, 1][0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    pred = int(proba >= THRESHOLD)

    # Log for online evaluation (minimal set)
    log_row = {
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "machineid": machineid,
        "proba": proba,
        "pred": pred,
        "model_version": MODEL_VERSION,
    }
    # add a few raw features for drift checks if present
    for k in ["volt", "rotate", "pressure", "vibration", "age", "model"]:
        if k in payload:
            log_row[k] = payload[k]
    append_parquet(PRED_LOG, log_row)

    LAT.labels("/predict").observe(time.time() - start)
    return {"prediction": pred, "probability": proba, "threshold": THRESHOLD, "model_version": MODEL_VERSION}

@APP.post("/feedback")
def feedback(body: FeedbackPayload) -> Dict[str, Any]:
    """Store ground-truth labels for later batch evaluation (Airflow job will compute metrics)."""
    REQS.labels("/feedback").inc()
    row = {
        "machineid": body.machineid,
        "event_time": body.event_time,
        "y_true": int(body.y_true),
        "ingested_at": pd.Timestamp.utcnow().isoformat(),
    }
    append_parquet(FDBK_LOG, row)
    return {"ok": True}

@APP.get("/metrics")
def metrics() -> Response:
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)