# Day 4 — Churn label + advanced features

Customers: **5,343**  |  Churned: **3,032**  |  Churn rate: **56.7%**

| Feature | Mean | Median | Std |
|---|---|---|---|
| frequency_trend | -0.022 | 0.000 | 0.413 |
| interpurchase_variance | 3476.673 | 261.838 | 9231.787 |
| discount_ratio | 0.013 | 0.000 | 0.038 |
| seasonal_concentration | 0.542 | 0.500 | 0.352 |

**Label definition.** `churn = 1` if the customer had no invoice in the 90 days after the cutoff (2011-09-09 → 2011-12-09). Features use only transactions before the cutoff; the label uses only transactions after it.

**Class imbalance note.** Churn is a minority class — accuracy is de-prioritized in favour of recall, F1 and ROC-AUC (PRD §3.2).
