from __future__ import annotations

from association_rules import main as run_association_rules
from clustering import main as run_clustering
from final_report import main as run_final_report
from model_diagnostics import main as run_model_diagnostics
from predict import main as run_sample_predictions
from preprocessing import main as run_preprocessing
from recall_optimization import main as run_recall_optimization
from train_model import main as run_baseline_models


def main() -> None:
    print("\n[1/7] Preprocessing and EDA outputs")
    run_preprocessing()

    print("\n[2/7] Baseline classification models")
    run_baseline_models()

    print("\n[3/7] Recall-optimized model benchmark")
    run_recall_optimization()

    print("\n[4/7] Clustering analysis")
    run_clustering()

    print("\n[5/7] Association rules")
    run_association_rules()

    print("\n[6/8] Model diagnostics")
    run_model_diagnostics()

    print("\n[7/8] Sample predictions")
    run_sample_predictions()

    print("\n[8/8] Final PDF report")
    run_final_report()


if __name__ == "__main__":
    main()
