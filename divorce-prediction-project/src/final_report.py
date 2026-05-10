from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from preprocessing import PROJECT_ROOT


FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FINAL_REPORT_PATH = REPORTS_DIR / "final_report.pdf"


def _add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.94, title, fontsize=18, fontweight="bold", va="top")
    y = 0.88
    for line in lines:
        fig.text(0.08, y, line, fontsize=10.5, va="top")
        y -= 0.035
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _add_table_page(pdf: PdfPages, title: str, df: pd.DataFrame, font_size: int = 8) -> None:
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=18)
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.35)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _add_image_page(pdf: PdfPages, title: str, image_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=18)
    image = plt.imread(image_path)
    ax.imshow(image)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_final_report(output_path: Path = FINAL_REPORT_PATH) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_comparison = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    kmeans_profile = pd.read_csv(REPORTS_DIR / "kmeans_cluster_profile.csv")
    rules = pd.read_csv(REPORTS_DIR / "fpgrowth_rules.csv").head(8)
    rule_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    recall_report_path = REPORTS_DIR / "recall_optimized_model_comparison.csv"
    recall_report = pd.read_csv(recall_report_path) if recall_report_path.exists() else None
    cv_report_path = REPORTS_DIR / "stratified_kfold_cv.csv"
    cv_report = pd.read_csv(cv_report_path) if cv_report_path.exists() else None
    permutation_path = REPORTS_DIR / "permutation_importance.csv"
    permutation_importance = pd.read_csv(permutation_path) if permutation_path.exists() else None
    model_importance_path = REPORTS_DIR / "model_feature_importance.csv"
    model_importance = pd.read_csv(model_importance_path) if model_importance_path.exists() else None
    cluster_risk_path = REPORTS_DIR / "cluster_risk_summary.csv"
    cluster_risk = pd.read_csv(cluster_risk_path) if cluster_risk_path.exists() else None

    best_accuracy = model_comparison.sort_values("Accuracy", ascending=False).iloc[0]
    best_recall = model_comparison.sort_values("Recall", ascending=False).iloc[0]

    summary_lines = [
        "Dataset: 5,000 rows and 22 columns after cleaning.",
        "Missing values after cleaning: 0.",
        "Duplicate rows after cleaning: 0.",
        f"Best accuracy model: {best_accuracy['Model']} ({best_accuracy['Accuracy']:.3f}).",
        f"Best recall model: {best_recall['Model']} ({best_recall['Recall']:.3f}).",
        "Random Forest was saved to outputs/models/random_forest.pkl.",
        "The original notebook conclusion is preserved: Random Forest has the highest accuracy,",
        "but its divorce-class recall is low, so it is weak for early-risk detection.",
    ]

    if recall_report is not None:
        high_recall = recall_report[recall_report["policy"] == "validation_recall_0.70"]
        if not high_recall.empty:
            recommended = high_recall.sort_values(["val_f2", "val_recall", "val_precision"], ascending=False).iloc[0]
            summary_lines.extend(
                [
                    "",
                    "Recall optimization result:",
                    f"Recommended model: {recommended['model']}.",
                    f"Feature set: {recommended.get('feature_set', 'raw')}.",
                    f"Threshold: {recommended['threshold']:.4f}.",
                    f"Test recall: {recommended['test_recall']:.3f}.",
                    f"Test precision: {recommended['test_precision']:.3f}.",
                    f"Test F1-score: {recommended['test_f1']:.3f}.",
                    f"Test F2-score: {recommended.get('test_f2', 0):.3f}.",
                ]
            )

    if cv_report is not None:
        cv_mean = cv_report[cv_report["fold"].astype(str) == "mean"]
        cv_std = cv_report[cv_report["fold"].astype(str) == "std"]
        if not cv_mean.empty and not cv_std.empty:
            summary_lines.extend(
                [
                    "",
                    "Stratified K-Fold validation:",
                    f"Mean recall: {float(cv_mean['recall'].iloc[0]):.3f} +/- {float(cv_std['recall'].iloc[0]):.3f}.",
                    f"Mean F2-score: {float(cv_mean['f2'].iloc[0]):.3f} +/- {float(cv_std['f2'].iloc[0]):.3f}.",
                ]
            )

    with PdfPages(output_path) as pdf:
        _add_text_page(pdf, "Divorce Prediction Project - Final Report", summary_lines)
        _add_table_page(pdf, "Classification Model Comparison", model_comparison.round(4), font_size=9)
        if recall_report is not None:
            recall_cols = [
                "feature_set",
                "model",
                "policy",
                "threshold",
                "test_accuracy",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_f2",
                "fp",
                "fn",
            ]
            recall_table = recall_report[recall_report["policy"] == "validation_recall_0.70"][recall_cols]
            _add_table_page(pdf, "High-Recall Model Comparison", recall_table.round(4), font_size=7)
        if cv_report is not None:
            cv_cols = ["fold", "threshold", "accuracy", "precision", "recall", "f1", "f2", "tp", "fp", "fn", "tn"]
            _add_table_page(pdf, "Stratified K-Fold CV", cv_report[cv_cols].round(4), font_size=7)
        if permutation_importance is not None:
            perm_cols = ["feature", "baseline_f2", "shuffled_f2_mean", "importance_f2_drop"]
            _add_table_page(pdf, "Permutation Importance by F2 Drop", permutation_importance[perm_cols].head(12).round(4), font_size=7)
        if model_importance is not None:
            _add_table_page(pdf, "AdaBoost Feature Importance", model_importance.head(12).round(4), font_size=7)
        if cluster_risk is not None:
            _add_table_page(pdf, "Cluster Risk Summary", cluster_risk.round(4), font_size=7)
        _add_table_page(pdf, "K-Means Cluster Profile", kmeans_profile.round(2), font_size=8)
        _add_table_page(pdf, "Top FP-Growth Divorce Rules", rules[rule_cols].round(4), font_size=6)

        for title, image_name in [
            ("Correlation Heatmap", "heatmap.png"),
            ("Random Forest Confusion Matrix", "confusion_matrix.png"),
            ("Recall-Optimized Confusion Matrix", "recall_optimized_confusion_matrix.png"),
            ("Precision-Recall Curves", "precision_recall_curves.png"),
            ("Permutation Importance", "permutation_importance.png"),
            ("Model Feature Importance", "model_feature_importance.png"),
            ("K-Means PCA Clusters", "pca_clusters.png"),
        ]:
            image_path = FIGURES_DIR / image_name
            if image_path.exists():
                _add_image_page(pdf, title, image_path)

    return output_path


def main() -> None:
    report_path = build_final_report()
    print(f"Saved final report: {report_path}")


if __name__ == "__main__":
    main()
