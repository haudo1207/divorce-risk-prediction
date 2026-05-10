from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _safe_divide(numerator: pd.Series, denominator: pd.Series | float, fallback: float = 0.0) -> pd.Series:
    result = numerator / denominator
    result = result.replace([np.inf, -np.inf], np.nan)
    return result.fillna(fallback)


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable relationship-risk features without using the target."""
    engineered = df.copy()

    engineered["relationship_quality_score"] = engineered[
        ["trust_score", "communication_score", "social_support"]
    ].mean(axis=1)
    engineered["relationship_risk_score"] = (
        (10 - engineered["trust_score"])
        + (10 - engineered["communication_score"])
        + engineered["financial_stress_level"]
        + engineered["conflict_frequency"]
        + engineered["infidelity_occurred"] * 4
        + engineered["domestic_violence_history"] * 5
        + engineered["mental_health_issues"] * 3
    )
    engineered["trust_communication_gap"] = (
        engineered["trust_score"] - engineered["communication_score"]
    ).abs()
    engineered["stress_to_support_ratio"] = _safe_divide(
        engineered["financial_stress_level"],
        engineered["social_support"] + 1,
    )
    engineered["conflict_to_trust_ratio"] = _safe_divide(
        engineered["conflict_frequency"],
        engineered["trust_score"] + 1,
    )
    engineered["income_per_child"] = _safe_divide(
        engineered["combined_income"],
        engineered["num_children"] + 1,
    )
    engineered["duration_age_ratio"] = _safe_divide(
        engineered["marriage_duration_years"],
        engineered["age_at_marriage"] + 1,
    )
    engineered["stress_trust_interaction"] = (
        engineered["financial_stress_level"] * (10 - engineered["trust_score"])
    )
    engineered["conflict_communication_interaction"] = (
        engineered["conflict_frequency"] * (10 - engineered["communication_score"])
    )

    engineered["low_trust_flag"] = (engineered["trust_score"] < 5).astype(int)
    engineered["low_communication_flag"] = (engineered["communication_score"] < 5).astype(int)
    engineered["high_conflict_flag"] = (engineered["conflict_frequency"] > 3).astype(int)
    engineered["high_financial_stress_flag"] = (engineered["financial_stress_level"] > 6).astype(int)
    engineered["long_marriage_flag"] = (engineered["marriage_duration_years"] > 15).astype(int)
    engineered["multiple_risk_events"] = (
        engineered[["infidelity_occurred", "domestic_violence_history", "mental_health_issues"]].sum(axis=1)
        >= 2
    ).astype(int)

    return engineered


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer for domain features."""

    def fit(self, x: pd.DataFrame, y=None):
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        return add_domain_features(x)

