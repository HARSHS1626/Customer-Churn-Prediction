# 📉 Customer Churn Prediction

An end-to-end Machine Learning project that predicts which telecom customers are likely to cancel their subscription — with churn probability, top reasons using SHAP, and a live Streamlit web app.

---

## Live Demo

> Enter any customer's details → Get churn risk % + exact reasons driving the prediction instantly.

---

## Project Structure
Customer-Churn-Prediction/
│
├── data/
│   └── telco_churn.csv          ← IBM Telco dataset
├── src/
│   ├── data_loader.py           ← Load + Clean data
│   ├── preprocessing.py         ← Encode + Scale + SMOTE
│   ├── model.py                 ← Train 4 models + Tune
│   └── evaluation.py            ← Metrics + SHAP
├── models/
│   ├── model.pkl                ← Saved tuned XGBoost
│   └── scaler.pkl               ← Saved StandardScaler
├── notebooks/
│   ├── eda_plots.png
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   ├── shap_summary.png
│   └── shap_importance.png
├── app.py                       ← Streamlit web app
├── requirements.txt
└── README.md

---

## Dataset

**IBM Telco Customer Churn** — publicly available on Kaggle

| Property | Value |
|---|---|
| Rows | 7,043 customers |
| Columns | 21 features |
| Target | Churn — Yes / No |
| Class balance | 73% No, 27% Yes — imbalanced |

---

## ML Pipeline — 10 Stages

| Stage | What happens |
|---|---|
| 1. Load Data | Read CSV, first look at shape, types, distributions |
| 2. Clean Data | Fix TotalCharges type, drop 11 null rows, remove duplicates |
| 3. EDA | Analyse churn patterns by contract, tenure, charges |
| 4. Preprocessing | Encode categories, scale numbers, split 80/20 |
| 5. Handle Imbalance | SMOTE on training data only — balanced to 50/50 |
| 6. Train 4 Models | Logistic Regression, Decision Tree, Random Forest, XGBoost |
| 7. Evaluate | Confusion matrix, F1, Recall, ROC-AUC for all models |
| 8. Tune | GridSearchCV on XGBoost — 240 combinations, 5-fold CV |
| 9. SHAP | Explain why each prediction was made — feature impact |
| 10. Deploy | Streamlit app — any new customer input → prediction |

---

## Model Results

| Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| Logistic Regression | 0.499 | 0.781 | 0.609 | 0.834 |
| Decision Tree | 0.508 | 0.599 | 0.550 | 0.694 |
| Random Forest | 0.568 | 0.602 | 0.584 | 0.813 |
| XGBoost (tuned) | 0.590 | 0.631 | 0.609 | 0.827 |

**Best model by AUC:** Logistic Regression — 0.834

**Best model for production (tuned):** XGBoost — AUC 0.827, Recall 0.631

---

## SHAP — Top 5 Features Driving Churn

| Rank | Feature | SHAP Value | Meaning |
|---|---|---|---|
| 1 | Contract_Two year | 0.712 | 2-year contract strongly reduces churn |
| 2 | tenure | 0.469 | Longer tenure = lower churn risk |
| 3 | InternetService_Fiber optic | 0.406 | Fiber customers churn more |
| 4 | Contract_One year | 0.373 | 1-year contract reduces churn |
| 5 | MonthlyCharges | 0.234 | Higher charges = higher churn risk |

---

## Key Findings from EDA

- Data is imbalanced — 73% stayed, 27% churned → used SMOTE
- Month-to-month contract has **43% churn rate** vs 3% for two-year
- Churned customers have average tenure of **17 months** vs 37 for loyal customers
- Fiber optic customers churn significantly more — expensive service
- High monthly charges strongly correlate with churn

---

## Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### 2. Create environment
```bash
conda create -n recommender python=3.11
conda activate recommender
pip install -r requirements.txt
```

### 3. Download dataset
Place `telco_churn.csv` in the `data/` folder.
Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### 4. Train models
```bash
python -m src.model
python -m src.evaluation
```

### 5. Run the app
```bash
streamlit run app.py
```

---

## Output — What the App Shows
Customer input  → Contract: Month-to-month
Tenure: 2 months
Monthly Charges: $95
Prediction      → 🔴 HIGH CHURN RISK — 84%
Top Reasons     → ⬆️ Contract_Two year    → increases churn
⬆️ tenure               → increases churn
⬆️ MonthlyCharges       → increases churn
⬇️ Partner              → reduces churn

---

## Key ML Concepts Covered

- Binary classification on real imbalanced data
- Class imbalance handling with SMOTE
- 4 models compared — Logistic Regression to XGBoost
- Hyperparameter tuning with GridSearchCV (240 combinations)
- Model explainability with SHAP values
- End-to-end deployment with Streamlit
- Proper train/test split with stratification
- StandardScaler fitted on train only — no data leakage

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core language |
| Pandas | Data loading and manipulation |
| Scikit-learn | Models, preprocessing, evaluation |
| XGBoost | Best performing model |
| imbalanced-learn | SMOTE for class imbalance |
| SHAP | Model explainability |
| Streamlit | Web app deployment |
| Matplotlib / Seaborn | Visualisations |

---

## Author

Built as a portfolio project demonstrating end-to-end ML skills — from raw data to deployed explainable model.