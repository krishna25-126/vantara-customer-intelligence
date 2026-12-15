# Day 7 — Sequence LSTM churn classifier

- **Test ROC-AUC:** 0.760
- **Test accuracy:** 0.703
- **Test recall (churned):** 0.767

**Input:** last 10 invoices per customer summarized as `[amount, gap_days, is_return]`. Sequences are padded on the left (chronological order preserved).
