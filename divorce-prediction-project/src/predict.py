from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from preprocessing import PROCESSED_DATA_PATH, PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "recall_optimized_model.pkl"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "reports" / "sample_predictions.csv"


def load_recall_optimized_model(path: str | Path = MODEL_PATH) -> dict:
    """Load the saved high-recall model bundle."""
    return joblib.load(path)


def predict_divorce_risk(df: pd.DataFrame, model_bundle: dict | None = None) -> pd.DataFrame:
    """Return positive-class probability and thresholded high-risk prediction."""
    if model_bundle is None:
        model_bundle = load_recall_optimized_model()

    model = model_bundle["model"]
    threshold = model_bundle["threshold"]

    risk_score = model.predict_proba(df)[:, 1]
    prediction = (risk_score >= threshold).astype(int)

    result = df.copy()
    result["divorce_risk_score"] = risk_score
    result["high_risk_prediction"] = prediction
    result["decision_threshold"] = threshold
    return result


def main() -> None:
    df = pd.read_csv(PROCESSED_DATA_PATH).drop(columns=["divorced"]).head(20)
    predictions = predict_divorce_risk(df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT_PATH, index=False)
    print(predictions[["divorce_risk_score", "high_risk_prediction", "decision_threshold"]].head(10).to_string(index=False))
    print(f"Saved sample predictions: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

