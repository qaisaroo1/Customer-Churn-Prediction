# Customer Churn Prediction System

End-to-end machine learning system to predict telecom customer churn and explain key risk drivers for retention teams (**GM DIGITAL STUDIO — AI & ML Internship**).

## Problem & Dataset

- **Dataset:** Kaggle Telco Customer Churn (`7,043` rows, `21` columns)
- **Target:** `Churn` (`Yes` / `No`)
- **Goal:** Identify high-risk customers early and surface actionable retention drivers rather than optimizing raw accuracy on an imbalanced dataset.

## Key EDA Findings (Task 2)

1. **Class Imbalance (~1 in 4 Churn):** `26.54%` (`1,869`) customers churned vs. `73.46%` (`5,174`) stayed. Raw accuracy alone is misleading, so modeling in Task 3+ will prioritize **Recall**, **F1-Score**, **ROC-AUC**, and **PR-AUC**.
2. **Contract Type is the Strongest Driver:** Month-to-month customers churn at **`42.71%`**, compared to `11.27%` (One year) and `2.83%` (Two year).
3. **Fiber Optic Risk:** Fiber optic subscribers churn at **`41.89%`**, more than double DSL users (`18.96%`) and nearly 6x customers without internet (`7.40%`).
4. **Early-Tenure Vulnerability:** Churners leave much earlier (median tenure `10.0` months vs. `38.0` months for retained customers).
5. **Higher Monthly Bills:** Churners pay higher monthly charges (median `$79.65` vs. `$64.43`).
6. **Data Quality (`TotalCharges`):** `TotalCharges` loaded as text due to `11` blank strings (`" "`), all belonging to brand-new customers (`tenure == 0`, `Churn == "No"`), safely filled with `0.0`.

## Leakage-Free Preprocessing Pipeline

1. **Row-level cleaning:** Drop `customerID`, convert `TotalCharges` to `float64` (fill `tenure == 0` blanks with `0.0`), consolidate `"No internet service"` / `"No phone service"` to `"No"`, and map `Churn` to `1`/`0`.
2. **Stratified 80/20 Split First:** `5,634` train / `1,409` test rows, preserving the exact `26.54%` churn ratio in both splits.
3. **In-Fold / Train-Only Fitting:** `ColumnTransformer` with `StandardScaler` (`tenure`, `MonthlyCharges`, `TotalCharges`), `passthrough` (`SeniorCitizen`), and `OneHotEncoder(handle_unknown="ignore")` fitted **strictly on `X_train`**, saved to `models/preprocessor.joblib` via `src/preprocessing.py`.

## Model Comparison Results (Task 3 — Stratified 5-Fold CV on Training Set)

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|
| **XGBoost (Tuned)** | 0.5151 | **0.8214** | 0.6331 | **0.8489** |
| **Random Forest (Tuned)** | 0.5282 | 0.7980 | **0.6355** | 0.8482 |
| Logistic Regression (Default) | 0.6531 | 0.5431 | 0.5924 | 0.8461 |
| XGBoost (Default) | **0.6597** | 0.5338 | 0.5898 | 0.8460 |
| Logistic Regression (Balanced) | 0.5175 | 0.8027 | 0.6291 | 0.8458 |
| XGBoost (Weighted) | 0.5252 | 0.7880 | 0.6302 | 0.8446 |
| Random Forest (Balanced) | 0.5667 | 0.6415 | 0.6017 | 0.8241 |
| Random Forest (Default) | 0.6302 | 0.4776 | 0.5429 | 0.8218 |
| Dummy (Most Frequent) | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

- **Selected Primary Candidate:** `XGBoost (Tuned)` (`0.8489` ROC-AUC, `82.14%` Recall, `0.6331` F1-Score), with `Random Forest (Tuned)` as a close runner-up (`0.8482` ROC-AUC, `0.6355` F1-Score).

## Final Held-Out Test Set Results (Task 4 — Evaluated Once)

| Evaluation | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|
| **Test Set (Default Threshold 0.50)** | 0.5059 | **0.8048** | 0.6213 | **0.8449** |
| **Test Set (CV-Optimal Threshold 0.55)** | **0.5263** | 0.7754 | **0.6270** | **0.8449** |

- **SHAP Business Insights:** Month-to-month contracts, early tenure, Fiber optic internet with higher monthly charges, and lack of `OnlineSecurity` / `TechSupport` are the strongest churn drivers.
- **Error Analysis (40 Severe Mistakes):** False Positives (median `tenure = 13.0` mo, `$78.18`/mo) match the high-risk profile; False Negatives (median `tenure = 35.0` mo, `$65.25`/mo) are loyal-looking customers who left due to external factors not captured in billing data.
- **Exported Pipeline:** Saved end-to-end `ColumnTransformer` + `XGBoost (Tuned)` pipeline to `models/final_churn_model.joblib`.

## Project Structure

```text
├── data/
│   └── archive/WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── final_churn_model.joblib
│   └── preprocessor.joblib
├── notebooks/
│   ├── eda_and_preproccessing.ipynb
│   ├── evaluation_and_insight.ipynb
│   └── modeling.ipynb
├── src/
│   ├── __init__.py
│   └── preprocessing.py
├── Task1/
│   └── Qaisar_Shabbir_Task_1_Project_Plan.docx
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup & Usage

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

