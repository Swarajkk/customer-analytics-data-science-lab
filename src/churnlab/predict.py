"""Load trained artifacts and score customer records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from churnlab.config import MODEL_DIR

SUPPORTED_MODELS = {"logistic_regression", "random_forest", "tensorflow_mlp"}


class ChurnPredictor:
    """Thin inference wrapper that enforces feature order and model selection."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        schema_path = self.model_dir / "feature_columns.json"
        if not schema_path.exists():
            raise FileNotFoundError("Model artifacts not found. Run `python -m churnlab.train` first.")
        self.feature_columns = json.loads(schema_path.read_text(encoding="utf-8"))
        self._models: dict[str, Any] = {}

    def _load_model(self, model_name: str):
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model {model_name!r}. Choose from {sorted(SUPPORTED_MODELS)}")
        if model_name not in self._models:
            if model_name == "tensorflow_mlp":
                try:
                    import tensorflow as tf
                except ImportError as exc:
                    raise RuntimeError("Install TensorFlow to use tensorflow_mlp inference.") from exc
                preprocessor = joblib.load(self.model_dir / "tensorflow_preprocessor.joblib")
                model = tf.keras.models.load_model(self.model_dir / "tensorflow_mlp.keras")
                self._models[model_name] = (preprocessor, model)
            else:
                self._models[model_name] = joblib.load(self.model_dir / f"{model_name}.joblib")
        return self._models[model_name]

    def predict(self, customers: list[dict[str, Any]], model_name: str = "logistic_regression") -> list[dict]:
        if not customers:
            raise ValueError("Provide at least one customer record.")
        frame = pd.DataFrame(customers)
        missing = [column for column in self.feature_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing required feature fields: {missing}")
        frame = frame[self.feature_columns].copy()
        # JSON clients often send numeric fields as strings; normalize them exactly as in training.
        for column in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

        if model_name == "tensorflow_mlp":
            preprocessor, model = self._load_model(model_name)
            matrix = preprocessor.transform(frame).astype("float32")
            probabilities = model.predict(matrix, verbose=0).reshape(-1)
        else:
            model = self._load_model(model_name)
            probabilities = model.predict_proba(frame)[:, 1]

        return [
            {
                "churn_probability": round(float(probability), 6),
                "predicted_churn": bool(probability >= 0.5),
                "model": model_name,
            }
            for probability in np.asarray(probabilities).reshape(-1)
        ]
