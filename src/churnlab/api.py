"""FastAPI inference service. Train the models before starting the service."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churnlab.predict import ChurnPredictor

app = FastAPI(
    title="Telco Churn Prediction API",
    version="1.0.0",
    description="Educational inference API for the Telco churn classification project.",
)

_predictor: ChurnPredictor | None = None


class PredictionRequest(BaseModel):
    customers: list[dict[str, Any]] = Field(min_length=1)
    model: Literal["logistic_regression", "random_forest", "tensorflow_mlp"] = "logistic_regression"


def get_predictor() -> ChurnPredictor:
    global _predictor
    if _predictor is None:
        model_dir = Path(os.getenv("CHURN_MODEL_DIR", "artifacts/models"))
        _predictor = ChurnPredictor(model_dir=model_dir)
    return _predictor


@app.get("/health")
def health() -> dict:
    try:
        get_predictor()
        return {"status": "ok", "models_directory": os.getenv("CHURN_MODEL_DIR", "artifacts/models")}
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Models are not trained. Run the training command first.")


@app.get("/schema")
def schema() -> dict:
    try:
        return {"required_features": get_predictor().feature_columns}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        results = get_predictor().predict(request.customers, request.model)
        return {"predictions": results}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
