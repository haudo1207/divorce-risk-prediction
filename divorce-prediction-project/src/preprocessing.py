from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "divorce_data.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_divorce.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

TARGET = "divorced"

NUMERIC_COLS = [
    "age_at_marriage",
    "marriage_duration_years",
    "num_children",
    "combined_income",
    "financial_stress_level",
    "communication_score",
    "conflict_frequency",
    "trust_score",
    "social_support",
    "shared_hobbies_count",
]

CATEGORICAL_COLS = [
    "education_level",
    "employment_status",
    "religious_compatibility",
    "marriage_type",
    "conflict_resolution_style",
    "cultural_background_match",
    "mental_health_issues",
    "infidelity_occurred",
    "domestic_violence_history",
    "counseling_attended",
    "pre_marital_cohabitation",
]

CLUSTER_FEATURES = [
    "combined_income",
    "financial_stress_level",
    "trust_score",
    "communication_score",
    "conflict_frequency",
    "marriage_duration_years",
    "social_support",
]


def load_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the divorce dataset from CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning decisions used in the original notebook."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def save_cleaned_data(
    raw_path: str | Path = RAW_DATA_PATH,
    output_path: str | Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Load raw data, clean it, and persist the processed CSV."""
    df = clean_data(load_data(raw_path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def split_for_random_forest(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Prepare one-hot encoded features for tree ensembles."""
    y = df[TARGET]
    x = pd.get_dummies(df.drop(columns=TARGET), drop_first=True)
    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def split_for_knn(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Prepare scaled one-hot encoded features for KNN."""
    x_train, x_test, y_train, y_test = split_for_random_forest(
        df,
        test_size=test_size,
        random_state=random_state,
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, y_train, y_test, scaler


def _binning(series: pd.Series, bins: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(series, bins=bins, labels=labels)


def split_for_id3(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Prepare discretized features for an entropy-based decision tree."""
    df_id3 = df.copy()

    df_id3["age_bin"] = _binning(
        df_id3["age_at_marriage"], [-float("inf"), 25, 35, float("inf")], ["Young", "Middle", "Late"]
    )
    df_id3["income_bin"] = _binning(
        df_id3["combined_income"], [-float("inf"), 30000, 70000, float("inf")], ["Low", "Medium", "High"]
    )
    df_id3["conflict_bin"] = _binning(
        df_id3["conflict_frequency"], [-float("inf"), 2, 5, float("inf")], ["Low", "Medium", "High"]
    )
    df_id3["trust_bin"] = _binning(
        df_id3["trust_score"], [-float("inf"), 3, 7, float("inf")], ["Low", "Medium", "High"]
    )
    df_id3["communication_bin"] = _binning(
        df_id3["communication_score"], [-float("inf"), 3, 7, float("inf")], ["Low", "Medium", "High"]
    )

    y = df_id3[TARGET]
    drop_cols = [
        "age_at_marriage",
        "combined_income",
        "conflict_frequency",
        "trust_score",
        "communication_score",
        TARGET,
    ]
    x = df_id3.drop(columns=drop_cols)

    mapping = {
        "Low": 0,
        "Medium": 1,
        "High": 2,
        "Young": 0,
        "Middle": 1,
        "Late": 2,
    }
    for col in ["age_bin", "income_bin", "conflict_bin", "trust_bin", "communication_bin"]:
        x[col] = x[col].map(mapping).astype(int)

    x = pd.get_dummies(x, drop_first=True, dtype=int)
    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def prepare_clustering_data(df: pd.DataFrame):
    """Scale the seven core numerical features used for clustering."""
    x = df[CLUSTER_FEATURES].copy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    x_scaled_df = pd.DataFrame(x_scaled, columns=CLUSTER_FEATURES, index=df.index)
    return x_scaled_df, scaler


def prepare_association_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Create boolean transaction features for Apriori and FP-Growth."""
    transactions = pd.DataFrame(index=df.index)

    transactions["Low_Trust"] = df["trust_score"] < 5
    transactions["Low_Communication"] = df["communication_score"] < 5
    transactions["High_Conflict"] = df["conflict_frequency"] > 3
    transactions["High_Financial_Stress"] = df["financial_stress_level"] > 6
    transactions["Long_Marriage"] = df["marriage_duration_years"] > 15
    transactions["Many_Children"] = df["num_children"] > 2
    transactions["Infidelity"] = df["infidelity_occurred"].astype(bool)
    transactions["Domestic_Violence"] = df["domestic_violence_history"].astype(bool)
    transactions["Mental_Health_Issue"] = df["mental_health_issues"].astype(bool)
    transactions["Divorced"] = df[TARGET].astype(bool)

    categorical_features = ["employment_status", "conflict_resolution_style"]
    dummies = pd.get_dummies(df[categorical_features], dtype=bool)
    return pd.concat([transactions, dummies], axis=1).astype(bool)


def plot_correlation_heatmap(df: pd.DataFrame, output_path: str | Path = FIGURES_DIR / "heatmap.png") -> None:
    """Save a correlation heatmap for numeric columns."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 9))
    corr = df.select_dtypes(include="number").corr()
    sns.heatmap(corr, cmap="coolwarm", annot=False, linewidths=0.4)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    df = save_cleaned_data()
    plot_correlation_heatmap(df)
    print(f"Saved cleaned dataset: {PROCESSED_DATA_PATH}")
    print(f"Saved heatmap: {FIGURES_DIR / 'heatmap.png'}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows after cleaning: {df.duplicated().sum()}")
    print(f"Missing values after cleaning: {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
