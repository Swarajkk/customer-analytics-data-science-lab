"""Shared helpers for the numbered, notebook-first learning path."""
from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churnlab.config import PROCESSED_DATA_DIR, RANDOM_STATE
from churnlab.data import load_raw_dataset
from churnlab.features import build_preprocessor, make_model_frame
from churnlab.metrics import classification_metrics

SPLIT_PATH = PROCESSED_DATA_DIR / "churn_splits.joblib"


def get_splits(force_rebuild: bool = False, data_path: str | Path | None = None) -> dict:
    """Return reproducible 70/15/15 stratified splits, caching the split locally.

    All transformations remain unfitted here. Each model notebook fits its own
    preprocessor on X_train only to prevent validation/test leakage.
    """
    if SPLIT_PATH.exists() and not force_rebuild and data_path is None:
        return joblib.load(SPLIT_PATH)

    raw = load_raw_dataset(Path(data_path) if data_path else None)
    X, y = make_model_frame(raw)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )
    splits = {
        "X_train": X_train, "X_valid": X_valid, "X_test": X_test,
        "y_train": y_train, "y_valid": y_valid, "y_test": y_test,
        "feature_columns": list(X.columns), "random_state": RANDOM_STATE,
    }
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(splits, SPLIT_PATH)
    return splits


def make_pipeline(estimator, X_train: pd.DataFrame) -> Pipeline:
    """Keep preprocessing and estimator together as a leakage-safe sklearn Pipeline."""
    return Pipeline([
        ("preprocessor", build_preprocessor(list(X_train.columns))),
        ("model", estimator),
    ])


def score_classifier(model, X, y, threshold: float = 0.5) -> dict:
    """Score a fitted binary classifier using its positive-class probabilities."""
    probabilities = model.predict_proba(X)[:, 1]
    return classification_metrics(y, probabilities, threshold=threshold)


def write_result(name: str, metrics: dict, filename: str | None = None) -> Path:
    """Write a compact JSON result under artifacts/reports/ for local use."""
    import json
    from churnlab.config import REPORT_DIR

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / (filename or f"{name}_metrics.json")
    output.write_text(json.dumps({"model": name, **metrics}, indent=2), encoding="utf-8")
    return output
