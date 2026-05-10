# Divorce Prediction Project

Project nay la pipeline phan tich va du doan nguy co ly hon. Muc tieu danh gia chinh la recall cua lop `divorced=1`, vi bai toan can han che bo sot cac truong hop co nguy co.

## Key Results

- Best screening model: AdaBoost with domain-engineered features.
- Test recall: `0.894`.
- Test F2-score: `0.727`.
- Stratified 5-fold CV mean recall: `0.779 +/- 0.110`.
- Stratified 5-fold CV mean F2-score: `0.662 +/- 0.060`.
- Main risk factors: `trust_score`, `infidelity_occurred`, `financial_stress_level`, `communication_score`, `domestic_violence_history`.
- Intended use: early-risk screening and analysis support, not automatic decision-making.

## Structure

```text
divorce-prediction-project/
+-- data/
|   +-- raw/divorce_data.csv
|   +-- processed/cleaned_divorce.csv
|   +-- README.md
+-- notebooks/
+-- src/
+-- outputs/
|   +-- figures/
|   +-- models/
|   +-- reports/
+-- requirements.txt
+-- README.md
+-- .gitignore
+-- LICENSE
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Main Commands

Lam sach du lieu:

```bash
python src/preprocessing.py
```

Train va so sanh KNN, Decision Tree ID3, Random Forest:

```bash
python src/train_model.py
```

Danh gia them cac mo hinh uu tien recall va threshold tuning:

```bash
python src/recall_optimization.py
```

Chay phan cum K-Means va Hierarchical:

```bash
python src/clustering.py
```

Khai pha luat ket hop Apriori va FP-Growth:

```bash
python src/association_rules.py
```

Tao bao cao PDF tong hop:

```bash
python src/final_report.py
```

Chay cross-validation, permutation importance va final insights:

```bash
python src/model_diagnostics.py
```

Chay toan bo pipeline:

```bash
python src/run_all.py
```

Chay thu model recall-optimized tren 20 dong mau:

```bash
python src/predict.py
```

## Outputs

Sau khi chay cac script, project se sinh ra:

- `outputs/figures/confusion_matrix.png`
- `outputs/figures/pca_clusters.png`
- `outputs/figures/kmeans_elbow.png`
- `outputs/models/random_forest.pkl`
- `outputs/models/recall_optimized_model.pkl`
- `outputs/reports/sample_predictions.csv`
- `outputs/reports/model_comparison.csv`
- `outputs/reports/recall_optimized_model_comparison.csv`
- `outputs/reports/stratified_kfold_cv.csv`
- `outputs/reports/permutation_importance.csv`
- `outputs/reports/model_feature_importance.csv`
- `outputs/reports/cluster_risk_summary.csv`
- `outputs/reports/final_insights.md`
- `outputs/reports/kmeans_cluster_profile.csv`
- `outputs/reports/hierarchical_cluster_profile.csv`
- `outputs/reports/apriori_rules.csv`
- `outputs/reports/fpgrowth_rules.csv`
- `outputs/reports/final_report.pdf`
