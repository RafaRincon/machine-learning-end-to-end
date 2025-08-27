from typing import Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score
import numpy as np


CATEGORICAL_COLS = ["model"]
TARGET_COL = "y"
NON_FEATURE_COLS = {"datetime", "y", "machineid"}


def _infer_numeric_columns(df: pd.DataFrame) -> list[str]:
    cats = set(CATEGORICAL_COLS)
    return [
        c for c in df.columns
        if c not in NON_FEATURE_COLS and c not in cats and pd.api.types.is_numeric_dtype(df[c])
    ]


def build_pipeline(model_type: str, numeric_cols: list[str]):
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=False), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    if model_type == "rf":
        clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    else:
        clf = LogisticRegression(max_iter=500, class_weight="balanced")

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    return pipe


def fit_and_eval(pipe: Pipeline, train: pd.DataFrame, valid: pd.DataFrame) -> Tuple[Pipeline, dict]:
    X_tr = train.drop(columns=[TARGET_COL])
    y_tr = train[TARGET_COL].values
    X_va = valid.drop(columns=[TARGET_COL])
    y_va = valid[TARGET_COL].values

    pipe.fit(X_tr, y_tr)

    # Metrics on validation
    proba = pipe.predict_proba(X_va)[:, 1]
    roc = roc_auc_score(y_va, proba)
    prec, rec, thr = precision_recall_curve(y_va, proba)
    pr_auc = np.trapz(prec[::-1], rec[::-1])  # area under PR

    # Choose threshold by max F1
    eps = 1e-12
    f1s = (2 * prec * rec) / (prec + rec + eps)
    best_idx = int(f1s.argmax())
    best_thr = thr[max(best_idx - 1, 0)] if best_idx < len(thr) else 0.5

    metrics = {
        "valid_roc_auc": float(roc),
        "valid_pr_auc": float(pr_auc),
        "best_threshold": float(best_thr),
        "best_precision": float(prec[best_idx]),
        "best_recall": float(rec[best_idx]),
        "best_f1": float(f1s[best_idx]),
    }
    return pipe, metrics