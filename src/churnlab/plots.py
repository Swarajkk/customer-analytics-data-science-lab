"""Small reusable plotting helpers for reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def save_eda_plots(frame: pd.DataFrame, target: pd.Series, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    target.value_counts().sort_index().plot(kind="bar", ax=axes[0])
    axes[0].set_title("Churn label count")
    axes[0].set_xlabel("Churn (0 = No, 1 = Yes)")
    axes[0].set_ylabel("Customers")
    frame["tenure"].plot(kind="hist", bins=24, ax=axes[1])
    axes[1].set_title("Customer tenure distribution")
    axes[1].set_xlabel("Tenure (months)")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_overview.png", dpi=150)
    plt.close(fig)


def save_confusion_plot(y_true, y_pred, model_name: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"{model_name}: confusion matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_roc_plot(y_true, prediction_map: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, probabilities in prediction_map.items():
        RocCurveDisplay.from_predictions(y_true, probabilities, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_title("ROC curves on the untouched test set")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)


def save_feature_importance(table: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    top = table.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Permutation importance (test set)")
    ax.set_xlabel("Decrease in F1 after permutation")
    fig.tight_layout()
    fig.savefig(output_dir / "permutation_importance.png", dpi=150)
    plt.close(fig)
