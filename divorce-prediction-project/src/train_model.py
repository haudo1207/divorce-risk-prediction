from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from evaluate import (
    evaluate_classifier,
    plot_confusion_matrix,
    print_classification_summary,
    save_model_comparison,
)
from preprocessing import (
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    load_data,
    split_for_id3,
    split_for_knn,
    split_for_random_forest,
)


MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def train_all_models(data_path: str | Path = PROCESSED_DATA_PATH):
    """Train KNN, ID3-style decision tree, and Random Forest."""
    df = load_data(data_path)

    x_train_knn, x_test_knn, y_train_knn, y_test_knn, _ = split_for_knn(df)
    x_train_id3, x_test_id3, y_train_id3, y_test_id3 = split_for_id3(df)
    x_train_rf, x_test_rf, y_train_rf, y_test_rf = split_for_random_forest(df)

    knn_model = KNeighborsClassifier(n_neighbors=3)
    knn_model.fit(x_train_knn, y_train_knn)

    id3_model = DecisionTreeClassifier(criterion="entropy", random_state=42)
    id3_model.fit(x_train_id3, y_train_id3)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(x_train_rf, y_train_rf)

    metrics = [
        evaluate_classifier(knn_model, x_test_knn, y_test_knn, "KNN"),
        evaluate_classifier(id3_model, x_test_id3, y_test_id3, "Decision Tree (ID3)"),
        evaluate_classifier(rf_model, x_test_rf, y_test_rf, "Random Forest"),
    ]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, MODELS_DIR / "random_forest.pkl")

    comparison = save_model_comparison(metrics, REPORTS_DIR / "model_comparison.csv")
    plot_confusion_matrix(rf_model, x_test_rf, y_test_rf, "Random Forest", FIGURES_DIR / "confusion_matrix.png")

    return {
        "knn": knn_model,
        "id3": id3_model,
        "random_forest": rf_model,
        "comparison": comparison,
        "random_forest_test": (x_test_rf, y_test_rf),
    }


def main() -> None:
    result = train_all_models()
    print(result["comparison"])
    x_test_rf, y_test_rf = result["random_forest_test"]
    print_classification_summary(result["random_forest"], x_test_rf, y_test_rf, "Random Forest")
    print(f"Saved model: {MODELS_DIR / 'random_forest.pkl'}")
    print(f"Saved confusion matrix: {FIGURES_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()

