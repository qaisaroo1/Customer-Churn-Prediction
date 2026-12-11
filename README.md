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
3. **In-Fold / Train-Only Fitting:** `ColumnTransformer` with `StandardScaler` (`tenure`, `MonthlyCharges`, `TotalCharges`), `passthrough` (`SeniorCitizen`), and `OneHotEncoder(handle_unknown="ignore")` fitted **strictly on `X_train`**.

## Project Structure

```text
├── data/
│   └── archive/WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── eda_and_preproccessing.ipynb
├── src/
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

Open `notebooks/eda_and_preproccessing.ipynb`, select the `.venv` kernel, and run all cells.
