import pandas as pd
from sklearn.linear_model import LogisticRegression

from churnlab import notebook_utils


def _small_raw_frame(rows: int = 100) -> pd.DataFrame:
    labels = ["No", "Yes"] * (rows // 2)
    return pd.DataFrame({
        "customerID": [f"C{i:04d}" for i in range(rows)],
        "Churn": labels,
        "SeniorCitizen": [i % 2 for i in range(rows)],
        "tenure": [i % 72 for i in range(rows)],
        "MonthlyCharges": [40.0 + (i % 20) for i in range(rows)],
        "TotalCharges": [str(100.0 + i) for i in range(rows)],
        "Contract": ["Month-to-month" if i % 3 else "Two year" for i in range(rows)],
    })


def test_get_splits_creates_stratified_non_overlapping_partitions(tmp_path, monkeypatch):
    split_path = tmp_path / "splits.joblib"
    monkeypatch.setattr(notebook_utils, "SPLIT_PATH", split_path)
    monkeypatch.setattr(notebook_utils, "load_raw_dataset", lambda *_args, **_kwargs: _small_raw_frame())

    result = notebook_utils.get_splits(force_rebuild=True)

    assert len(result["X_train"]) + len(result["X_valid"]) + len(result["X_test"]) == 100
    assert set(result["X_train"].index).isdisjoint(result["X_valid"].index)
    assert set(result["X_train"].index).isdisjoint(result["X_test"].index)
    assert set(result["X_valid"].index).isdisjoint(result["X_test"].index)
    assert abs(result["y_train"].mean() - 0.5) < 0.02
    assert split_path.exists()


def test_make_pipeline_and_score_classifier():
    X = pd.DataFrame({
        "tenure": [1, 2, 3, 4, 5, 6, 7, 8],
        "MonthlyCharges": [30, 35, 40, 45, 70, 75, 80, 85],
        "Contract": ["short"] * 4 + ["long"] * 4,
    })
    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    pipeline = notebook_utils.make_pipeline(LogisticRegression(max_iter=500), X)
    pipeline.fit(X, y)
    metrics = notebook_utils.score_classifier(pipeline, X, y)
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["true_positive"] + metrics["false_negative"] == 4
