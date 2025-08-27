"""
Train baseline model and log EVERYTHING to MLflow (no local disk writes).
- Loads processed splits from data/processed/
- Builds a scikit-learn Pipeline
- Logs params/metrics/artifacts to MLflow at http://mlflow:5000
- Auto-promotes best run to Production in MLflow Model Registry

Usage:
  python scripts/train.py --model logreg   # or --model rf
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Make local package importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.pm.config import paths, cfg  # noqa: E402

TARGET_COL = "y"
CATEGORICAL_COLS = ["model"]
NON_FEATURE_COLS = {"datetime", "y", "machineid"}

# --------- MLflow config ----------
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT", "pdm-batch")
MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "pdm_model")

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT_NAME)
print(f"[train] MLflow tracking URI = {mlflow.get_tracking_uri()}")
print(f"[train] MLflow experiment   = {EXPERIMENT_NAME}")
print(f"[train] MLflow model name   = {MODEL_NAME}")


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p = paths.processed_dir
    train = pd.read_parquet(p / "train.parquet")
    valid = pd.read_parquet(p / "valid.parquet")
    test = pd.read_parquet(p / "test.parquet")
    return train, valid, test


def infer_numeric_columns(df: pd.DataFrame) -> list[str]:
    cats = set(CATEGORICAL_COLS)
    return [
        c for c in df.columns
        if c not in NON_FEATURE_COLS and c not in cats and pd.api.types.is_numeric_dtype(df[c])
    ]


def build_pipeline(model_type: str, numeric_cols: list[str]) -> Pipeline:
    """Return a sklearn Pipeline with preprocessing + classifier."""
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler(with_mean=False)),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    if model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
        )
    else:
        clf = LogisticRegression(
            solver="liblinear",
            max_iter=2000,
            class_weight="balanced",
        )

    return Pipeline(steps=[("pre", pre), ("clf", clf)])


def eval_on_valid(pipe: Pipeline, valid: pd.DataFrame) -> dict:
    """Compute ROC-AUC, PR-AUC and best-F1 threshold on validation."""
    Xv = valid.drop(columns=[TARGET_COL]); yv = valid[TARGET_COL].values
    proba = pipe.predict_proba(Xv)[:, 1]
    roc = roc_auc_score(yv, proba)
    prec, rec, thr = precision_recall_curve(yv, proba)
    pr_auc = np.trapz(prec[::-1], rec[::-1])
    eps = 1e-12
    f1s = (2 * prec * rec) / (prec + rec + eps)
    best_idx = int(f1s.argmax())
    best_thr = thr[max(best_idx - 1, 0)] if best_idx < len(thr) else 0.5
    return {
        "valid_roc_auc": float(roc),
        "valid_pr_auc": float(pr_auc),
        "best_threshold": float(best_thr),
        "best_precision": float(prec[best_idx]),
        "best_recall": float(rec[best_idx]),
        "best_f1": float(f1s[best_idx]),
    }


def get_prev_best_pr_auc(experiment_name: str) -> float:
    """Look up the best valid_pr_auc so far in this experiment."""
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return -1.0
    # Fetch runs and get best metric
    df = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=5000)
    if df.empty or "metrics.valid_pr_auc" not in df.columns:
        return -1.0
    return float(pd.to_numeric(df["metrics.valid_pr_auc"], errors="coerce").max())


def maybe_register_and_promote(run_id: str, metric_now: float) -> None:
    """If current run beats previous best PR-AUC, register and promote to Production."""
    best_prev = get_prev_best_pr_auc(EXPERIMENT_NAME)
    if metric_now > best_prev:
        print(f"[train] New best PR-AUC ({metric_now:.4f} > {best_prev:.4f}). Registering + promoting...")
        # Register the logged model (artifact_path='model' below)
        result = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=MODEL_NAME)
        # Move to Production (archive previous Production versions)
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=result.version,
            stage="Production",
            archive_existing_versions=True,
        )
    else:
        print(f"[train] Not a new best PR-AUC ({metric_now:.4f} <= {best_prev:.4f}). No promotion.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    args = parser.parse_args()

    train, valid, test = load_splits()
    Xtr = train.drop(columns=[TARGET_COL]); ytr = train[TARGET_COL].values
    if Xtr.shape[0] == 0:
        raise RuntimeError(
            f"Empty training set: Xtr={Xtr.shape}. Increase data window or disable LIGHT_MODE."
        )

    numeric_cols = infer_numeric_columns(Xtr)
    pipe = build_pipeline(args.model, numeric_cols)

    with mlflow.start_run(run_name=f"train_{args.model}") as run:
        # Params
        mlflow.log_params({
            "model_type": args.model,
            "telemetry_windows": list(cfg.telemetry_windows),
            "error_windows": list(cfg.error_windows),
            "freq": cfg.freq,
        })

        # Fit
        pipe.fit(Xtr, ytr)

        # Signature (cast ints in the example to float64 to avoid MLflow warning)
        X_example = Xtr.head(5).copy()
        int_cols = X_example.select_dtypes(include=["int", "int32", "int64"]).columns.tolist()
        if int_cols:
            X_example[int_cols] = X_example[int_cols].astype("float64")
        proba_example = pipe.predict_proba(X_example)[:, 1]
        signature = infer_signature(X_example, proba_example)

        # Metrics
        metrics = eval_on_valid(pipe, valid)
        mlflow.log_metrics({
            "valid_roc_auc": metrics["valid_roc_auc"],
            "valid_pr_auc": metrics["valid_pr_auc"],
            "best_precision": metrics["best_precision"],
            "best_recall": metrics["best_recall"],
            "best_f1": metrics["best_f1"],
        })
        mlflow.log_dict(metrics, "metrics.json")

        # Model artifact (goes to MLflow artifact store)
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            signature=signature,
            input_example=X_example,
        )

        # Auto-promotion in MLflow Registry
        maybe_register_and_promote(run.info.run_id, metrics["valid_pr_auc"])

        print("[train] Done. Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()