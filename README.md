# 📡 Telecom Customer Churn Prediction

Predicting which telecom customers are likely to churn (cancel their
subscription) using demographic, account, and service-usage data — so the
business can act *before* the customer leaves, not after.

## 📌 Project Overview

Customer churn is one of the biggest revenue risks for subscription-based
telecom companies. This project analyzes historical customer data to:

- Understand **why** customers leave (EDA on tenure, contract type, charges,
  services used, etc.)
- Build and compare multiple **machine learning models** (Logistic Regression,
  Random Forest, SVM, AdaBoost, XGBoost) to predict churn
- Evaluate models using accuracy, precision, recall, F1-score, and confusion
  matrices to find the best trade-off for a real business use case
- Identify the **key drivers of churn** so the business can act on them, not
  just predict them

## 💼 Business Problem

Telecom companies operate in a highly competitive market where acquiring a
new customer costs significantly more than retaining an existing one. Without
a way to flag at-risk customers early, the retention team only finds out a
customer is unhappy *after* they've already cancelled.

**Goal:** Build a model that flags customers likely to churn *in advance*, so
the business can proactively offer discounts, better plans, or support to
retain them — reducing revenue loss and improving customer lifetime value.

**Key questions this project answers:**
- What percentage of customers churn, and how costly is that to the business?
- Which customer segments (contract type, tenure, charges, services) churn the most?
- Can we reliably predict churn using account and usage data alone?
- Which model gives the best balance of catching churners (recall) vs. false alarms (precision)?

## 🗂️ Planned Project Structure

```
telecom-churn-prediction/
├── Telecom_Customer_Churn_Prediction.ipynb   # EDA + modeling + evaluation notebook
├── Telco_Customer_Churn.csv                  # raw dataset
├── requirements.txt                          # project dependencies
├── LICENSE
└── README.md
```

**Notebook flow (planned pipeline):**

1. **Data Loading** — read raw CSV, inspect structure
2. **Data Cleaning** — fix `TotalCharges` type, handle missing values, drop ID column
3. **Exploratory Data Analysis (EDA)** — churn distribution, demographics, contract type, charges vs. churn
4. **Feature Engineering** — encode categorical variables, create dummy variables
5. **Model Building** — train Logistic Regression, Random Forest, SVM, AdaBoost, XGBoost
6. **Model Evaluation** — accuracy, precision, recall, F1-score, confusion matrix per model
7. **Model Comparison & Recommendation** — pick the best model for the business use case

## 📊 Dataset

- **7,043 customers**, 21 features (demographics, account info, services subscribed)
- **Target:** `Churn` (Yes/No)


## 🤖 Models Covered

| Model | Purpose |
|---|---|
| Logistic Regression | Simple, interpretable baseline |
| Random Forest | Captures non-linear relationships, gives feature importance |
| Support Vector Machine (SVM) | Strong performance on complex boundaries |
| AdaBoost | Boosting-based ensemble |
| XGBoost | High-performance gradient boosting |

See the notebook for full evaluation metrics, confusion matrices, and the
final model comparison/recommendation.

## 🛠️ Tech Stack

Python, pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, Jupyter.

## 📄 License

MIT — see [LICENSE](LICENSE).

## 💡 Key Insights

- **Contract type is the strongest churn driver** — month-to-month customers
  churn far more than customers on one-year or two-year contracts, since
  they face no penalty for leaving anytime.
- **Low tenure = high churn risk** — customers in their first few months are
  the most likely to leave; churn drops sharply as tenure increases, showing
  loyalty builds over time.
- **Higher monthly charges correlate with higher churn** — customers paying
  more (often fiber optic + add-on services) churn more, likely due to
  price sensitivity or unmet expectations.
- **Lack of add-on services increases churn** — customers without Online
  Security or Tech Support churn more, suggesting these services add
  perceived value/stickiness.
- **Electronic check payment method sees higher churn** — customers on
  automatic payment methods (bank transfer/credit card) tend to be more
  stable, likely correlating with contract commitment.
- **Senior citizens churn more** — roughly double the churn rate of
  non-senior customers, worth a targeted retention approach.

## ✅ Recommendations

- **Incentivize longer contracts** — offer discounts or perks to shift
  month-to-month customers onto one/two-year plans, directly reducing churn.
- **Focus retention efforts on new customers** — set up onboarding check-ins
  or introductory offers during the first 3–6 months, the highest-risk window.
- **Bundle value-added services** — promote Online Security, Tech Support,
  and Device Protection as bundled offers, since customers without them churn more.
- **Review pricing for high-charge segments** — customers with high monthly
  bills (e.g. Fiber Optic users) are prime churn candidates; consider
  loyalty discounts or better-value plans for this group.
- **Encourage automatic payment methods** — nudge customers away from
  electronic check towards auto-pay (bank transfer/credit card), which
  correlates with lower churn.
- **Prioritize model recall over raw accuracy** — since missing a churner
  is costlier than a false alarm, tune the classification threshold to
  catch more at-risk customers even if it means a few extra false positives.
- **Deploy as an early-warning system** — score customers monthly and flag
  high churn-probability accounts to the retention team before they cancel.

## 🚀 Future Work

- **Improve recall on the churn class** via class-weighting, threshold
  tuning, or cost-sensitive learning (missing a churner is expensive).
- **Hyperparameter tuning** (GridSearchCV / RandomizedSearchCV / Optuna)
  across all models for a more rigorous comparison.
- **Try additional models** — LightGBM, CatBoost, and stacked/ensemble
  approaches combining multiple models.
- **Feature engineering** — tenure buckets, average monthly spend,
  service-count features, interaction terms between contract type and charges.
- **Explainability** — add SHAP/LIME to explain individual predictions to
  the business team, not just global feature importance.
- **Deploy as a live tool** — wrap the trained model in a Streamlit app
  (or API) so the retention team can score customers in real time.
- **Monitor model drift** — retrain periodically as customer behavior and
  market conditions change over time.
- **A/B test retention actions** — once churn predictions are used to
  trigger interventions (discounts, calls), measure their actual impact
  on retention rate.
