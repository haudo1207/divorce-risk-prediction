from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import fbeta_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_engineering import DomainFeatureEngineer
from preprocessing import PROCESSED_DATA_PATH, PROJECT_ROOT, TARGET, load_data, prepare_association_transactions
from recall_optimization import choose_thresholds, metrics_at_threshold, predict_scores


FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MODEL_PATH = MODELS_DIR / "recall_optimized_model.pkl"


def _build_adaboost_pipeline(x_reference: pd.DataFrame, random_state: int = 42) -> Pipeline:
    engineered_reference = DomainFeatureEngineer().fit_transform(x_reference)
    categorical_cols = engineered_reference.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numeric_cols = [col for col in engineered_reference.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("features", DomainFeatureEngineer()),
            ("preprocess", preprocessor),
            ("model", AdaBoostClassifier(random_state=random_state)),
        ]
    )


def run_stratified_kfold_cv(
    data_path: str | Path = PROCESSED_DATA_PATH,
    n_splits: int = 5,
    target_recall: float = 0.70,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate the recommended model with nested threshold tuning inside each fold."""
    df = load_data(data_path)
    x = df.drop(columns=TARGET)
    y = df[TARGET]

    outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []

    for fold, (train_val_idx, test_idx) in enumerate(outer_cv.split(x, y), start=1):
        x_train_val = x.iloc[train_val_idx]
        y_train_val = y.iloc[train_val_idx]
        x_test = x.iloc[test_idx]
        y_test = y.iloc[test_idx]

        x_train, x_val, y_train, y_val = train_test_split(
            x_train_val,
            y_train_val,
            test_size=0.25,
            random_state=random_state + fold,
            stratify=y_train_val,
        )

        model = _build_adaboost_pipeline(x_train, random_state=random_state)
        model.fit(x_train, y_train)

        val_scores = predict_scores(model, x_val)
        high_recall_policy = [
            policy for policy in choose_thresholds(y_val, val_scores, target_recall) if policy.name.startswith("validation_recall")
        ]
        policy = high_recall_policy[0] if high_recall_policy else choose_thresholds(y_val, val_scores, target_recall)[1]

        test_scores = predict_scores(model, x_test)
        test_metrics = metrics_at_threshold(y_test, test_scores, policy.threshold)
        rows.append(
            {
                "fold": fold,
                "threshold": policy.threshold,
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "f2": test_metrics["f2"],
                "tp": test_metrics["tp"],
                "fp": test_metrics["fp"],
                "fn": test_metrics["fn"],
                "tn": test_metrics["tn"],
            }
        )

    cv_results = pd.DataFrame(rows)
    summary = cv_results.drop(columns=["fold"]).agg(["mean", "std"]).reset_index().rename(columns={"index": "fold"})
    output = pd.concat([cv_results, summary], ignore_index=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(REPORTS_DIR / "stratified_kfold_cv.csv", index=False)
    return output


def _load_model_bundle() -> dict:
    return joblib.load(MODEL_PATH)


def _f2_with_threshold(model, x: pd.DataFrame, y: pd.Series, threshold: float) -> float:
    scores = predict_scores(model, x)
    y_pred = (scores >= threshold).astype(int)
    return fbeta_score(y, y_pred, beta=2, zero_division=0)


def run_permutation_importance(
    data_path: str | Path = PROCESSED_DATA_PATH,
    random_state: int = 42,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Permutation importance on original input columns using F2 drop."""
    df = load_data(data_path)
    x = df.drop(columns=TARGET)
    y = df[TARGET]

    _, x_test, _, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )

    bundle = _load_model_bundle()
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    baseline_f2 = _f2_with_threshold(model, x_test, y_test, threshold)

    rows = []
    for col in x_test.columns:
        shuffled_scores = []
        for repeat in range(n_repeats):
            shuffled = x_test.copy()
            shuffled[col] = shuffled[col].sample(frac=1, random_state=random_state + repeat).to_numpy()
            shuffled_scores.append(_f2_with_threshold(model, shuffled, y_test, threshold))
        shuffled_f2 = pd.Series(shuffled_scores)
        rows.append(
            {
                "feature": col,
                "baseline_f2": baseline_f2,
                "shuffled_f2_mean": shuffled_f2.mean(),
                "shuffled_f2_std": shuffled_f2.std(),
                "importance_f2_drop": baseline_f2 - shuffled_f2.mean(),
            }
        )

    importance = pd.DataFrame(rows).sort_values("importance_f2_drop", ascending=False)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    importance.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    plot_permutation_importance(importance)
    return importance


def run_model_feature_importance() -> pd.DataFrame:
    """Extract AdaBoost feature importances after domain feature engineering and encoding."""
    bundle = _load_model_bundle()
    model = bundle["model"]
    estimator = model.named_steps["model"]

    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    preprocessor = model.named_steps["preprocess"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in feature_names
    ]
    importance = pd.DataFrame(
        {
            "feature": clean_names,
            "importance": estimator.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    importance.to_csv(REPORTS_DIR / "model_feature_importance.csv", index=False)
    plot_model_feature_importance(importance)
    return importance


def plot_model_feature_importance(importance: pd.DataFrame, top_n: int = 15) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    top = importance.head(top_n).sort_values("importance")

    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["importance"], color="#6b8f3a")
    plt.xlabel("AdaBoost feature importance")
    plt.title("Model Feature Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_feature_importance.png", dpi=150)
    plt.close()


def plot_permutation_importance(importance: pd.DataFrame, top_n: int = 12) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    top = importance.head(top_n).sort_values("importance_f2_drop")

    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["importance_f2_drop"], color="#2f6f9f")
    plt.xlabel("F2 drop after permutation")
    plt.title("Permutation Importance for High-Recall Model")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close()


def build_final_insights() -> str:
    """Connect classification, clustering, and association rules into one analysis narrative."""
    model_report = pd.read_csv(REPORTS_DIR / "recall_optimized_model_comparison.csv")
    high_recall = model_report[model_report["policy"] == "validation_recall_0.70"]
    recommended = high_recall.sort_values(["val_f2", "val_recall", "val_precision"], ascending=False).iloc[0]

    importance = pd.read_csv(REPORTS_DIR / "permutation_importance.csv")
    model_importance_path = REPORTS_DIR / "model_feature_importance.csv"
    model_importance = pd.read_csv(model_importance_path) if model_importance_path.exists() else pd.DataFrame()
    top_features = importance.head(8)["feature"].tolist()
    top_model_features = model_importance.head(8)["feature"].tolist() if not model_importance.empty else []

    cluster_profile = pd.read_csv(REPORTS_DIR / "kmeans_cluster_profile.csv")
    clustered_path = REPORTS_DIR / "clustered_divorce_data.csv"
    clustered = pd.read_csv(clustered_path) if clustered_path.exists() else pd.DataFrame()
    if not clustered.empty:
        cluster_risk = (
            clustered.groupby("Cluster")["divorced"]
            .agg(divorce_rate="mean", sample_count="count")
            .reset_index()
        )
        cluster_summary = cluster_profile.merge(cluster_risk, on="Cluster", how="left")
    else:
        cluster_summary = cluster_profile.copy()
        cluster_summary["divorce_rate"] = 0
        cluster_summary["sample_count"] = 0
    cluster_summary.to_csv(REPORTS_DIR / "cluster_risk_summary.csv", index=False)
    riskiest_cluster = cluster_summary.sort_values("divorce_rate", ascending=False).iloc[0]

    rules = pd.read_csv(REPORTS_DIR / "fpgrowth_rules.csv").head(5)
    rule_lines = [
        f"- {row['antecedents']} -> {row['consequents']} (confidence={row['confidence']:.3f}, lift={row['lift']:.3f})"
        for _, row in rules.iterrows()
    ]

    transactions = prepare_association_transactions(load_data(PROCESSED_DATA_PATH))
    risk_items = ["Low_Trust", "Low_Communication", "High_Financial_Stress", "Infidelity", "Mental_Health_Issue"]
    item_rates = transactions[risk_items].mean().sort_values(ascending=False)
    item_lines = [f"- {item}: {rate:.1%}" for item, rate in item_rates.items()]

    insight = f"""# Final Insights

## Modeling conclusion

The recommended screening model is **{recommended['model']}** using the **{recommended['feature_set']}** feature set.
It was selected from the high-recall policy group using validation F2-score, because F2 gives more weight to recall than precision.

- Threshold: {recommended['threshold']:.4f}
- Test recall: {recommended['test_recall']:.3f}
- Test precision: {recommended['test_precision']:.3f}
- Test F1-score: {recommended['test_f1']:.3f}
- Test F2-score: {recommended['test_f2']:.3f}
- False negatives: {int(recommended['fn'])}
- False positives: {int(recommended['fp'])}

This means the model is suitable for early-risk screening, not for automatic decisions. It catches most positive cases but produces many false positives.

## Most influential input factors

Permutation importance with F2-score points to these key variables:

{chr(10).join(f'- {feature}' for feature in top_features)}

Model feature importance after domain feature engineering points to:

{chr(10).join(f'- {feature}' for feature in top_model_features)}

## Clustering insight

K-Means cluster **{int(riskiest_cluster['Cluster'])}** has the highest observed divorce rate, but the gap between clusters is modest.
This means clustering is useful for segmentation, while classification and association rules provide stronger risk signals.
Its profile is:

- Divorce rate: {riskiest_cluster['divorce_rate']:.1%}
- Sample count: {int(riskiest_cluster['sample_count'])}
- Financial stress: {riskiest_cluster['financial_stress_level']:.2f}
- Conflict frequency: {riskiest_cluster['conflict_frequency']:.2f}
- Trust score: {riskiest_cluster['trust_score']:.2f}
- Communication score: {riskiest_cluster['communication_score']:.2f}
- Social support: {riskiest_cluster['social_support']:.2f}

## Association-rule insight

The strongest high-risk rules also emphasize low trust, low communication, infidelity, financial stress, and mental-health indicators:

{chr(10).join(rule_lines)}

Risk item prevalence in the transaction table:

{chr(10).join(item_lines)}

## Overall interpretation

Across the model, clustering, and association rules, the recurring risk pattern is not a single variable. The consistent signal is a combination of:

- weakened trust,
- weak communication,
- high financial stress,
- infidelity or other serious relationship events,
- mental-health pressure,
- conflict patterns.

The final recommendation is to position the project as a decision-support and screening analysis, with recall prioritized to reduce missed high-risk cases.
"""

    (REPORTS_DIR / "final_insights.md").write_text(insight, encoding="utf-8")
    return insight


def main() -> None:
    cv_results = run_stratified_kfold_cv()
    importance = run_permutation_importance()
    model_importance = run_model_feature_importance()
    build_final_insights()

    print("Stratified K-Fold CV")
    print(cv_results.to_string(index=False))
    print("\nTop permutation importance")
    print(importance.head(12).round(4).to_string(index=False))
    print("\nTop model feature importance")
    print(model_importance.head(12).round(4).to_string(index=False))
    print(f"\nSaved CV report: {REPORTS_DIR / 'stratified_kfold_cv.csv'}")
    print(f"Saved importance report: {REPORTS_DIR / 'permutation_importance.csv'}")
    print(f"Saved model importance report: {REPORTS_DIR / 'model_feature_importance.csv'}")
    print(f"Saved final insights: {REPORTS_DIR / 'final_insights.md'}")


if __name__ == "__main__":
    main()
