# Day 3 — RFM / CLV customer feature report

Cutoff date: **2011-09-09**  |  Customers: **5,343**

| Feature | Mean | Median | Std |
|---|---|---|---|
| recency_days | 207.46 | 164.00 | 176.67 |
| frequency | 6.93 | 3.00 | 14.13 |
| monetary | 2453.16 | 740.73 | 11647.26 |
| avg_order_value | 282.60 | 223.68 | 534.97 |
| avg_basket_size | 18.62 | 8.89 | 84.69 |
| return_rate | 0.04 | 0.00 | 0.13 |
| engagement_score | 0.46 | 0.47 | 0.17 |
| historical_clv | 2453.16 | 740.73 | 11647.26 |

**Leakage guard.** All features use only transactions with `InvoiceDate < 2011-09-09`. The 90-day window after the cutoff (to 2011-12-09) is reserved for the churn label, computed separately in Day 4.
