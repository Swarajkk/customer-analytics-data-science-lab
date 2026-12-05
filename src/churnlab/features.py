"""Data preparation and leakage-conscious preprocessing."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnlab.config import ID_COLUMN, TARGET_COLUMN, TARGET_MAPPING

NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def make_model_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate target from predictors, coerce numeric charges, and exclude the ID.

    Missing TotalCharges values are intentionally left missing here. The imputer is
    fitted only on training data inside the sklearn preprocessing pipeline.
    """
    frame = raw.copy()
    y = frame[TARGET_COLUMN].map(TARGET_MAPPING).astype("int8")
    X = frame.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"].astype(str).str.strip(), errors="coerce")
    X["SeniorCitizen"] = pd.to_numeric(X["SeniorCitizen"], errors="coerce")
    return X, y


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Build numeric/categorical preprocessing that can be safely reused at inference."""
    numeric = [column for column in NUMERIC_COLUMNS if column in feature_columns]
    categorical = [column for column in feature_columns if column not in numeric]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
