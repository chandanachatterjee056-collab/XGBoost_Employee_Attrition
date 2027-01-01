# Employee Attrition Prediction using XGBoost

A machine learning classification project built with **XGBoost** to predict employee turnover and identify key retention drivers using HR analytics data.

---

## Overview
Employee turnover creates high recruitment, onboarding, and productivity costs. This repository trains a gradient-boosted decision tree model (XGBoost) to flag employees at risk of leaving (`Attrition = Yes`) and uses **SHAP (SHapley Additive exPlanations)** to highlight the primary factors behind each prediction.

## Dataset
* **Source:** [IBM HR Analytics Employee Attrition & Performance Dataset (Kaggle)](https://kaggle.com)
* **Size:** 1,470 employee records across 35 features
* **Target Variable:** `Attrition` (`Yes` / `No` — ~16.1% positive class imbalance)
* **Top Predictive Features:** `OverTime`, `MonthlyIncome`, `Age`, `JobSatisfaction`, `YearsAtCompany`, `StockOptionLevel`, and `WorkLifeBalance`

---

## Project Structure
```text
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Raw dataset
├── notebooks/
│   └── employee_attrition_xgboost.ipynb        # EDA, preprocessing, training & SHAP analysis
├── models/
│   └── xgboost_attrition_model.json            # Saved XGBoost model artifact
├── app.py                                      # Interactive web dashboard (Streamlit / Flask)
├── requirements.txt                            # Python dependencies
└── README.md
```

---

## Tech Stack
* **Language:** Python 3.10+
* **Data Manipulation:** `pandas`, `numpy`
* **Modeling & Tuning:** `xgboost`, `scikit-learn`
* **Explainability:** `shap`
* **Visualization & UI:** `matplotlib`, `seaborn`, `streamlit`

---

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com
   cd employee-attrition-xgboost
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Jupyter Notebook or Web App**
   ```bash
   jupyter notebook notebooks/employee_attrition_xgboost.ipynb
   # Or launch the interactive prediction interface:
   streamlit run app.py
   ```

---

## Methodology & Workflow
1. **Data Cleaning:** Drop zero-variance columns (`EmployeeCount`, `Over18`, `StandardHours`) and identifier fields (`EmployeeNumber`).
2. **Feature Encoding:** Convert binary targets (`Yes`/`No` to `1`/`0`) and apply one-hot or ordinal encoding to categorical variables (`BusinessTravel`, `Department`, `JobRole`, `OverTime`).
3. **Handling Class Imbalance:** Tune XGBoost's `scale_pos_weight` parameter (or apply SMOTE) to account for the ~16% attrition rate.
4. **Hyperparameter Tuning:** Optimize `max_depth`, `learning_rate`, `n_estimators`, and `subsample` via stratified cross-validation.
5. **Model Explainability:** Generate global feature importance and individual force plots using `TreeExplainer` from SHAP.

---

## Results & Evaluation
*(Update these metrics with your specific run outputs)*

| Metric | Score |
| :--- | :--- |
| **Accuracy** | ~86% – 88% |
| **ROC-AUC** | ~0.88+ |
| **Precision (Attrition = Yes)** | ~0.85+ |
| **Recall (Attrition = Yes)** | ~0.75+ |

---

## License
This project is licensed under the MIT License.
