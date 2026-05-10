from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    fbeta_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from feature_engineering import DomainFeatureEngineer
from preprocessing import PROCESSED_DATA_PATH, PROJECT_ROOT, TARGET, load_data


FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


@dataclass(frozen=True)
class ThresholdPolicy:
    name: str
    threshold: float


def build_preprocessor(df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create a robust preprocessing pipeline fitted only on the training split."""
    x = df.drop(columns=TARGET) if TARGET in df.columns else df
    categorical_cols = x.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numeric_cols = [col for col in x.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_cols, categorical_cols


def candidate_models(random_state: int = 42) -> dict[str, object]:
    """Models worth checking when recall for the positive class matters."""
    return {
        "Logistic Regression Balanced": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Logistic Regression Balanced C0.3": LogisticRegression(
            C=0.3,
            max_iter=3000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree Balanced": DecisionTreeClassifier(
            criterion="entropy",
            class_weight="balanced",
            min_samples_leaf=20,
            random_state=random_state,
        ),
        "Random Forest Balanced": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Random Forest Recall": RandomForestClassifier(
            n_estimators=500,
            class_weight={0: 1, 1: 2.2},
            max_depth=8,
            min_samples_leaf=8,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Extra Trees Balanced": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Extra Trees Recall": ExtraTreesClassifier(
            n_estimators=500,
            class_weight={0: 1, 1: 2.2},
            max_depth=10,
            min_samples_leaf=8,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "AdaBoost": AdaBoostClassifier(random_state=random_state),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced",
            max_iter=250,
            learning_rate=0.04,
            random_state=random_state,
        ),
        "SVC Balanced": SVC(
            class_weight="balanced",
            probability=True,
            random_state=random_state,
        ),
    }


def predict_scores(model: Pipeline, x: pd.DataFrame) -> pd.Series:
    """Return positive-class scores for threshold-based evaluation."""
    if hasattr(model, "predict_proba"):
        return pd.Series(model.predict_proba(x)[:, 1], index=x.index)
    scores = model.decision_function(x)
    return pd.Series(scores, index=x.index)


def metrics_at_threshold(y_true, scores, threshold: float) -> dict[str, float]:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def choose_thresholds(y_val, val_scores, target_recall: float = 0.70) -> list[ThresholdPolicy]:
    """Choose thresholds on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_val, val_scores)
    threshold_rows = []

    for idx, threshold in enumerate(thresholds):
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float((2 * precision[idx] * recall[idx]) / (precision[idx] + recall[idx] + 1e-12)),
            }
        )

    threshold_df = pd.DataFrame(threshold_rows)
    best_f1 = threshold_df.sort_values(["f1", "recall"], ascending=False).iloc[0]
    high_recall = threshold_df[threshold_df["recall"] >= target_recall]

    policies = [
        ThresholdPolicy("default_0.50", 0.50),
        ThresholdPolicy("validation_best_f1", float(best_f1["threshold"])),
    ]

    if not high_recall.empty:
        best_high_recall = high_recall.sort_values(["precision", "f1"], ascending=False).iloc[0]
        policies.append(ThresholdPolicy(f"validation_recall_{target_recall:.2f}", float(best_high_recall["threshold"])))

    return policies


def plot_precision_recall_curves(curve_data: dict[str, tuple[pd.Series, pd.Series]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))

    for model_name, (y_test, test_scores) in curve_data.items():
        precision, recall, _ = precision_recall_curve(y_test, test_scores)
        ap = average_precision_score(y_test, test_scores)
        plt.plot(recall, precision, linewidth=2, label=f"{model_name} (AP={ap:.3f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrix_from_counts(row: pd.Series, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(cm, cmap="Blues")
    feature_set = row["feature_set"] if "feature_set" in row else "features"
    ax.set_title(f"{row['model']} [{feature_set}] - {row['policy']}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], ["No divorce", "Divorce"])
    ax.set_yticks([0, 1], ["No divorce", "Divorce"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", color="black", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_recall_experiment(
    data_path: str | Path = PROCESSED_DATA_PATH,
    random_state: int = 42,
    target_recall: float = 0.70,
) -> pd.DataFrame:
    df = load_data(data_path)
    x = df.drop(columns=TARGET)
    y = df[TARGET]

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=0.25,
        random_state=random_state,
        stratify=y_train_val,
    )

    rows = []
    curve_data = {}
    fitted_models = {}
    feature_sets = {
        "raw": "passthrough",
        "domain_engineered": DomainFeatureEngineer(),
    }

    for feature_set, feature_step in feature_sets.items():
        x_train_features = (
            feature_step.fit_transform(x_train, y_train)
            if feature_step != "passthrough"
            else x_train
        )

        for model_name, estimator in candidate_models(random_state).items():
            preprocessor, _, _ = build_preprocessor(x_train_features)
            # Mutual information selection helps some linear/kernel models after one-hot encoding,
            # while keeping all generated features inside the train/validation/test pipeline.
            selector = SelectKBest(score_func=mutual_info_classif, k="all")
            model = Pipeline(
                steps=[
                    ("features", feature_step),
                    ("preprocess", preprocessor),
                    ("select", selector),
                    ("model", estimator),
                ]
            )
            model.fit(x_train, y_train)
            val_scores = predict_scores(model, x_val)
            test_scores = predict_scores(model, x_test)
            curve_label = f"{model_name} [{feature_set}]"
            curve_data[curve_label] = (y_test, test_scores)
            fitted_models[(feature_set, model_name)] = model

            val_auc = roc_auc_score(y_val, val_scores)
            val_ap = average_precision_score(y_val, val_scores)
            test_auc = roc_auc_score(y_test, test_scores)
            test_ap = average_precision_score(y_test, test_scores)

            for policy in choose_thresholds(y_val, val_scores, target_recall=target_recall):
                val_metrics = metrics_at_threshold(y_val, val_scores, policy.threshold)
                test_metrics = metrics_at_threshold(y_test, test_scores, policy.threshold)
                rows.append(
                    {
                        "feature_set": feature_set,
                        "model": model_name,
                        "policy": policy.name,
                        "threshold": policy.threshold,
                        "val_accuracy": val_metrics["accuracy"],
                        "val_precision": val_metrics["precision"],
                        "val_recall": val_metrics["recall"],
                        "val_f1": val_metrics["f1"],
                        "val_f2": val_metrics["f2"],
                        "val_roc_auc": val_auc,
                        "val_pr_auc": val_ap,
                        "test_accuracy": test_metrics["accuracy"],
                        "test_precision": test_metrics["precision"],
                        "test_recall": test_metrics["recall"],
                        "test_f1": test_metrics["f1"],
                        "test_f2": test_metrics["f2"],
                        "test_roc_auc": test_auc,
                        "test_pr_auc": test_ap,
                        "tn": test_metrics["tn"],
                        "fp": test_metrics["fp"],
                        "fn": test_metrics["fn"],
                        "tp": test_metrics["tp"],
                    }
                )

    results = pd.DataFrame(rows).sort_values(
        ["test_recall", "test_f1", "test_precision"],
        ascending=False,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "recall_optimized_model_comparison.csv", index=False)
    plot_precision_recall_curves(curve_data, FIGURES_DIR / "precision_recall_curves.png")

    # Recommended model: use the explicit high-recall policy selected on validation.
    # The validation_best_f1 policy can collapse into predicting almost every case as positive
    # on this dataset, which raises recall but is weak as a screening model.
    recommended = results[results["policy"] == f"validation_recall_{target_recall:.2f}"]
    if recommended.empty:
        recommended = results
    recommended_row = recommended.sort_values(["val_f2", "val_recall", "val_precision"], ascending=False).iloc[0]

    joblib.dump(
        {
            "model": fitted_models[(recommended_row["feature_set"], recommended_row["model"])],
            "threshold": float(recommended_row["threshold"]),
            "feature_set": recommended_row["feature_set"],
            "policy": recommended_row["policy"],
            "target": TARGET,
        },
        MODELS_DIR / "recall_optimized_model.pkl",
    )
    plot_confusion_matrix_from_counts(recommended_row, FIGURES_DIR / "recall_optimized_confusion_matrix.png")

    return results


def main() -> None:
    results = run_recall_experiment()
    display_cols = [
        "model",
        "feature_set",
        "policy",
        "threshold",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_f2",
        "test_roc_auc",
        "test_pr_auc",
        "fp",
        "fn",
    ]
    print(results[display_cols].head(20).round(4).to_string(index=False))
    print(f"\nSaved comparison: {REPORTS_DIR / 'recall_optimized_model_comparison.csv'}")
    print(f"Saved model: {MODELS_DIR / 'recall_optimized_model.pkl'}")
    print(f"Saved PR curve: {FIGURES_DIR / 'precision_recall_curves.png'}")


if __name__ == "__main__":
    main()
