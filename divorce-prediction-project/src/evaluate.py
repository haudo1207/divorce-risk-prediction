from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)


def evaluate_classifier(model, x_test, y_test, model_name: str) -> dict[str, float]:
    """Return the core classification metrics used in the notebook."""
    y_pred = model.predict(x_test)
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
    }


def print_classification_summary(model, x_test, y_test, model_name: str) -> None:
    """Print a detailed report for notebook or CLI usage."""
    y_pred = model.predict(x_test)
    metrics = evaluate_classifier(model, x_test, y_test, model_name)

    print(f"\n========== {model_name} ==========")
    print(f"Accuracy: {metrics['Accuracy']:.4f}")
    print(f"Recall:   {metrics['Recall']:.4f}")
    print(f"F1-score: {metrics['F1-Score']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


def plot_confusion_matrix(model, x_test, y_test, model_name: str, output_path: str | Path) -> None:
    """Save a confusion matrix chart."""
    y_pred = model.predict(x_test)
    cm = confusion_matrix(y_test, y_pred)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No divorce (0)", "Divorce (1)"],
        yticklabels=["No divorce (0)", "Divorce (1)"],
    )
    plt.title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_model_comparison(metrics: list[dict[str, float]], output_path: str | Path) -> pd.DataFrame:
    """Save model comparison sorted by recall."""
    df = pd.DataFrame(metrics).sort_values(by="Recall", ascending=False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df

