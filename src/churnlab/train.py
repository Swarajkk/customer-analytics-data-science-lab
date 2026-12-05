"""Train and compare scikit-learn models and a TensorFlow MLP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churnlab.config import (
    FIGURE_DIR,
    MODEL_DIR,
    RANDOM_STATE,
    REPORT_DIR,
)
from churnlab.data import load_raw_dataset
from churnlab.features import build_preprocessor, make_model_frame
from churnlab.metrics import classification_metrics
from churnlab.plots import (
    save_confusion_plot,
    save_eda_plots,
    save_feature_importance,
    save_roc_plot,
)


def train(args: argparse.Namespace) -> dict:
    raw = load_raw_dataset(Path(args.data) if args.data else None)
    X, y = make_model_frame(raw)
    feature_columns = list(X.columns)

    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    save_eda_plots(X, y, FIGURE_DIR)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    metrics_by_model: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}
    fitted_models = {}

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor(feature_columns)), ("model", estimator)]
        )
        pipeline.fit(x_train, y_train)
        probabilities = pipeline.predict_proba(x_test)[:, 1]
        labels = (probabilities >= args.threshold).astype(int)
        result = classification_metrics(y_test, probabilities, args.threshold)
        metrics_by_model[name] = result
        predictions[name] = probabilities
        fitted_models[name] = pipeline
        joblib.dump(pipeline, MODEL_DIR / f"{name}.joblib")
        save_confusion_plot(y_test, labels, name, FIGURE_DIR)

    if not args.skip_tensorflow:
        from churnlab.tensorflow_model import build_keras_model

        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow is required unless you pass --skip-tensorflow."
            ) from exc

        tf.keras.utils.set_random_seed(RANDOM_STATE)
        tf_preprocessor = build_preprocessor(feature_columns)
        x_train_tf = tf_preprocessor.fit_transform(x_train).astype("float32")
        x_test_tf = tf_preprocessor.transform(x_test).astype("float32")
        keras_model = build_keras_model(x_train_tf.shape[1])
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
            ),
        ]
        history = keras_model.fit(
            x_train_tf,
            y_train.to_numpy(),
            validation_split=0.2,
            epochs=args.epochs,
            batch_size=64,
            callbacks=callbacks,
            verbose=2,
            class_weight={0: 1.0, 1: float((y_train == 0).sum() / max((y_train == 1).sum(), 1))},
        )
        tf_probabilities = keras_model.predict(x_test_tf, verbose=0).reshape(-1)
        tf_labels = (tf_probabilities >= args.threshold).astype(int)
        metrics_by_model["tensorflow_mlp"] = classification_metrics(
            y_test, tf_probabilities, args.threshold
        )
        predictions["tensorflow_mlp"] = tf_probabilities
        keras_model.save(MODEL_DIR / "tensorflow_mlp.keras")
        joblib.dump(tf_preprocessor, MODEL_DIR / "tensorflow_preprocessor.joblib")
        pd.DataFrame(history.history).to_csv(REPORT_DIR / "tensorflow_training_history.csv", index=False)
        save_confusion_plot(y_test, tf_labels, "tensorflow_mlp", FIGURE_DIR)

    results_table = (
        pd.DataFrame(metrics_by_model)
        .T.reset_index(names="model")
        .sort_values("pr_auc", ascending=False)
    )
    results_table.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    (REPORT_DIR / "metrics.json").write_text(
        json.dumps(metrics_by_model, indent=2), encoding="utf-8"
    )
    save_roc_plot(y_test, predictions, FIGURE_DIR)

    # Permutation importance explains the strongest tree model on held-out records.
    rf_pipeline = fitted_models["random_forest"]
    importance = permutation_importance(
        rf_pipeline,
        x_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        scoring="f1",
        n_jobs=-1,
    )
    importance_table = pd.DataFrame(
        {"feature": feature_columns, "importance": importance.importances_mean}
    ).sort_values("importance", ascending=False)
    importance_table.to_csv(REPORT_DIR / "permutation_importance.csv", index=False)
    save_feature_importance(importance_table, FIGURE_DIR)

    model_card = {
        "project": "Telco Customer Churn Prediction",
        "target": "Churn (Yes=1, No=0)",
        "features": feature_columns,
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "random_state": RANDOM_STATE,
        "threshold": args.threshold,
        "metrics": metrics_by_model,
        "caveat": (
            "Historical sample dataset; a random split demonstrates the workflow but does not "
            "establish future-period performance or causal retention impact."
        ),
    }
    (REPORT_DIR / "model_card.json").write_text(
        json.dumps(model_card, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2), encoding="utf-8"
    )

    print("\nModel comparison (sorted by PR-AUC):")
    print(results_table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nModels saved to: {MODEL_DIR}")
    print(f"Reports saved to: {REPORT_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")
    return metrics_by_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None, help="Optional path to the raw CSV")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--skip-tensorflow", action="store_true")
    args = parser.parse_args()
    if not 0.05 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.05 and 0.5")
    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    return args


if __name__ == "__main__":
    train(parse_args())
