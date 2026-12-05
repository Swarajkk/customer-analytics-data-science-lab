"""Basic subgroup performance audit; descriptive fairness screening, not certification."""

from __future__ import annotations

import argparse
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from churnlab.config import MODEL_DIR, REPORT_DIR
from churnlab.data import load_raw_dataset
from churnlab.features import make_model_frame
from churnlab.predict import ChurnPredictor


def subgroup_audit(model_name: str = "logistic_regression") -> pd.DataFrame:
    raw = load_raw_dataset()
    X, y = make_model_frame(raw)
    # This is a diagnostic split only. For formal fairness analysis, pre-register
    # metrics, confidence intervals, minimum group sizes and intended decision use.
    from sklearn.model_selection import train_test_split

    _, x_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    predictor = ChurnPredictor(MODEL_DIR)
    scores = predictor.predict(x_test.to_dict(orient="records"), model_name)
    probabilities = [item["churn_probability"] for item in scores]
    rows = []
    for attribute in ("gender", "SeniorCitizen"):
        group_values = raw.loc[x_test.index, attribute].astype(str)
        for group in sorted(group_values.unique()):
            mask = group_values.to_numpy() == group
            truth = y_test.to_numpy()[mask]
            pred = (pd.Series(probabilities).to_numpy()[mask] >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "n": int(mask.sum()),
                    "precision": float(precision_score(truth, pred, zero_division=0)),
                    "recall": float(recall_score(truth, pred, zero_division=0)),
                    "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
                    "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
                }
            )
    result = pd.DataFrame(rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(REPORT_DIR / "subgroup_audit.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="logistic_regression")
    args = parser.parse_args()
    print(subgroup_audit(args.model).to_string(index=False))
