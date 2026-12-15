# Day 2 — Data cleaning report (Online Retail II)

| Metric | Value |
|---|---|
| Rows in | 1,067,371 |
| Rows after clean | 1,033,036 |
| Missing Customer ID | 243,007 |
| Exact duplicates dropped | 34,335 |
| Return/cancellation lines (kept, flagged) | 22,496 |
| Price anomalies <=0 (kept, flagged) | 6,019 |
| Admin StockCodes (flagged) | 5,625 |

**Design choices.** Missing Customer IDs are kept but flagged so the
customer-level pipeline can filter them while the product-level analysis
retains the rows. Return lines are *kept* per PRD §5.3 because return
behavior is itself a predictive signal; they are flagged, not deleted.
Price anomalies are flagged rather than dropped for the same reason.
