# Customer Churn Prediction

> Identifying telecom customers at risk of churning using interpretable classification models.

## Problem Definition

Customer churn costs telecom companies billions annually — acquiring a new customer costs 5–7× more than retaining one. This project builds a production-ready ML pipeline to predict churn probability from behavioral and contract data, with SHAP-based explanations for each prediction.

**Business question**: Which customers are likely to leave in the next billing cycle, and why?

## Dataset

- **Source**: [Kaggle — Telco Customer Churn (IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size**: 7,043 customers × 20 features
- **Target**: `Churn` (binary: Yes/No, ~26% positive rate)
- **Notable challenge**: Class imbalance, mix of contract/usage/demographic features

To reproduce: download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle and place in `data/raw/`.

## Project Structure

```
customer-churn-prediction/
├── data/
│   ├── raw/          # Kaggle CSV (not committed)
│   └── processed/    # Cleaned, encoded data
├── notebooks/
│   ├── 01_eda.ipynb           # Business-focused EDA
│   ├── 02_pipeline.ipynb      # sklearn Pipeline construction
│   └── 03_modeling.ipynb      # Model comparison & SHAP analysis
├── src/
│   ├── features.py   # ColumnTransformer pipeline
│   ├── train.py      # Training with CV
│   └── evaluate.py   # Threshold tuning, metrics, SHAP
├── models/
├── reports/figures/
├── requirements.txt
└── README.md
```

## Approach

### 1. EDA Key Findings
- Month-to-month contracts churn at ~43% vs ~3% for two-year contracts
- Customers without internet add-ons (OnlineSecurity, TechSupport) churn significantly more
- Tenure strongly predicts retention: first 12 months are the highest-risk window
- Electronic check payment correlates with higher churn vs auto-pay methods

### 2. Handling Class Imbalance
Three strategies compared:
- `class_weight='balanced'` in classifier
- SMOTE oversampling (imblearn)
- Post-hoc threshold optimization on Precision-Recall curve

### 3. sklearn Pipeline
Full `Pipeline` + `ColumnTransformer` to prevent data leakage and enable clean deployment:
```python
Pipeline([
    ('preprocessor', ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(), categorical_features),
    ])),
    ('classifier', LGBMClassifier()),
])
```

### 4. Models Compared

| Model | AUC-ROC | F1-macro | Notes |
|-------|---------|----------|-------|
| Logistic Regression | baseline | baseline | Interpretable baseline |
| Random Forest | — | — | |
| XGBoost | — | — | |
| **LightGBM** | **0.8463 ± 0.0125** | **0.7199 ± 0.0077** | **Final model** |

### 5. Model Interpretability
SHAP TreeExplainer used to produce:
- Global feature importance (beeswarm plot)
- Local explanations for individual predictions
- Business-readable insights on churn drivers

## Results

| Metric | Score |
|--------|-------|
| AUC-ROC (5-fold CV) | **0.8463 ± 0.0125** |
| F1-macro (5-fold CV) | **0.7199 ± 0.0077** |

## Key Findings

Top churn drivers (SHAP analysis):
1. **Contract type** — month-to-month is the single strongest predictor
2. **Tenure** — short-tenure customers are at highest risk; loyalty sharply reduces churn
3. **MonthlyCharges** — higher bills without perceived value drive churn
4. **Internet service add-ons** — absence of OnlineSecurity/TechSupport increases risk
5. **Payment method** — electronic check (non-autopay) correlates with churn

## How to Reproduce

```bash
conda activate ds-projects
pip install -r requirements.txt
jupyter lab
```

## Technologies

Python 3.10 · pandas · scikit-learn · LightGBM · XGBoost · SHAP · imbalanced-learn
