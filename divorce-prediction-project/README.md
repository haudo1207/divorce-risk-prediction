# Divorce Risk Prediction & Relationship Analytics

This project builds an end-to-end data analytics and machine learning pipeline for **divorce risk screening**. The goal is not to make an automatic decision about a relationship, but to identify high-risk cases for further review and analysis.

Because this is an early-warning problem, the main modeling objective is **high recall for the positive class** (`divorced = 1`). Accuracy alone is not a reliable metric here, because a model can achieve moderate accuracy while missing most actual divorce cases.

## Key Results

| Metric | Result |
| --- | ---: |
| Best screening model | AdaBoost + domain-engineered features |
| Test recall | `0.894` |
| Test precision | `0.416` |
| Test F1-score | `0.568` |
| Test F2-score | `0.727` |
| Stratified 5-fold CV recall | `0.779 +/- 0.110` |
| Stratified 5-fold CV F2-score | `0.662 +/- 0.060` |

Main recurring risk factors:

- `trust_score`
- `infidelity_occurred`
- `financial_stress_level`
- `communication_score`
- `domestic_violence_history`

Important limitation: the selected model favors recall and produces many false positives. It is suitable for screening and decision support, not for automatic real-world decisions.

## Why AdaBoost Was Selected

The project uses two modeling stages.

### 1. Baseline Models

The original notebook compared three simple baseline models:

- K-Nearest Neighbors
- Decision Tree / ID3-style classifier
- Random Forest

Baseline result:

| Model | Accuracy | Recall | F1-score |
| --- | ---: | ---: | ---: |
| Decision Tree (ID3) | `0.526` | `0.450` | `0.430` |
| KNN | `0.538` | `0.349` | `0.376` |
| Random Forest | `0.592` | `0.161` | `0.239` |

Random Forest had the best accuracy, but it missed most actual divorce cases. Its recall was only `0.161`, which is weak for an early-warning use case.

### 2. Recall-Oriented Model Selection

After the baseline stage, the project expanded the benchmark to models and strategies better aligned with the business objective:

- Logistic Regression with class weighting
- Decision Tree with class weighting
- Random Forest with class weighting
- Extra Trees
- SVC with class weighting
- Gradient Boosting
- Hist Gradient Boosting
- AdaBoost
- Domain feature engineering
- Threshold tuning on a validation set
- F2-score based model selection

AdaBoost with domain-engineered features was selected because it achieved the strongest recall-oriented performance in the high-recall policy group:

| Model | Feature Set | Threshold | Accuracy | Precision | Recall | F1 | F2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AdaBoost | domain_engineered | `0.311` | `0.458` | `0.416` | `0.894` | `0.568` | `0.727` |

This trade-off is intentional: for screening, missing high-risk cases is more costly than generating false positives.

## Project Structure

```text
divorce-prediction-project/
+-- data/
|   +-- raw/
|   |   +-- divorce_data.csv
|   +-- processed/
|   |   +-- cleaned_divorce.csv
|   +-- README.md
+-- notebooks/
|   +-- 01_data_understanding.ipynb
|   +-- 02_preprocessing_eda.ipynb
|   +-- 03_classification_models.ipynb
|   +-- 04_clustering_analysis.ipynb
|   +-- 05_association_rules.ipynb
|   +-- 06_final_evaluation.ipynb
+-- src/
|   +-- preprocessing.py
|   +-- feature_engineering.py
|   +-- train_model.py
|   +-- recall_optimization.py
|   +-- model_diagnostics.py
|   +-- evaluate.py
|   +-- clustering.py
|   +-- association_rules.py
|   +-- final_report.py
|   +-- predict.py
|   +-- run_all.py
+-- outputs/
|   +-- figures/
|   +-- reports/
|   +-- models/
+-- requirements.txt
+-- README.md
+-- .gitignore
+-- LICENSE
```

## Workflow

The project covers:

1. Data understanding and cleaning
2. Exploratory data analysis
3. Baseline classification models
4. Recall-oriented model selection
5. Domain feature engineering
6. Threshold tuning
7. Stratified K-Fold validation
8. Permutation importance and model feature importance
9. K-Means and hierarchical clustering
10. Apriori and FP-Growth association rules
11. Final PDF report and insight summary

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Full Pipeline

```bash
python src/run_all.py
```

## Run Individual Steps

Preprocessing and EDA outputs:

```bash
python src/preprocessing.py
```

Baseline classification models:

```bash
python src/train_model.py
```

Recall-oriented model benchmark:

```bash
python src/recall_optimization.py
```

Clustering analysis:

```bash
python src/clustering.py
```

Association rules:

```bash
python src/association_rules.py
```

Cross-validation, feature importance, and final insights:

```bash
python src/model_diagnostics.py
```

Generate the final PDF report:

```bash
python src/final_report.py
```

Sample prediction run:

```bash
python src/predict.py
```

## Important Outputs

Portfolio-ready outputs included in the repository:

- `outputs/reports/final_report.pdf`
- `outputs/reports/final_insights.md`
- `outputs/reports/model_comparison.csv`
- `outputs/reports/recall_optimized_model_comparison.csv`
- `outputs/reports/stratified_kfold_cv.csv`
- `outputs/reports/permutation_importance.csv`
- `outputs/reports/model_feature_importance.csv`
- `outputs/reports/cluster_risk_summary.csv`
- `outputs/figures/precision_recall_curves.png`
- `outputs/figures/permutation_importance.png`
- `outputs/figures/model_feature_importance.png`
- `outputs/figures/recall_optimized_confusion_matrix.png`

Model pickle files are ignored by Git to keep the repository lightweight. They can be regenerated by running the pipeline.

## Final Insight Summary

Classification, clustering, and association rules point to a consistent risk pattern:

- weakened trust,
- weak communication,
- high financial stress,
- infidelity or other serious relationship events,
- domestic violence history,
- mental-health pressure,
- conflict patterns.

K-Means clustering is useful for segmentation, but the difference in observed divorce rates across clusters is modest. The strongest signals come from the supervised model and association rules.

## Suggested CV Description

```text
Divorce Risk Prediction & Relationship Analytics
- Built an end-to-end ML pipeline for divorce risk screening using Python, pandas, scikit-learn, and mlxtend.
- Improved positive-class recall from 16.1% baseline Random Forest to 89.4% using feature engineering, threshold tuning, and recall-oriented model selection.
- Validated the selected model with Stratified K-Fold CV, achieving mean recall of 77.9% and mean F2-score of 66.2%.
- Generated diagnostics including permutation importance, feature importance, clustering profiles, association rules, and a final PDF insight report.
```

