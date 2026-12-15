# Day 10 — LIME local explanation (single customer)

Customer row index: borderline (predicted churn prob = **0.50**)

| Feature rule | LIME weight |
|---|---|
| recency_days <= 48.00 | -0.2012 |
| 0.47 < engagement_score <= 0.58 | -0.0793 |
| avg_basket_size > 13.36 | +0.0603 |
| 417.00 < total_units <= 1161.50 | -0.0396 |
| 0.23 < seasonal_concentration <= 0.50 | -0.0393 |
| 1.00 < frequency <= 3.00 | -0.0280 |

**Interpretation.** Positive weights push the model toward churn; negative weights push away. LIME fits a local linear surrogate around this customer, while SHAP computes Shapley values — they should agree on the dominant features but can disagree on fine detail.
