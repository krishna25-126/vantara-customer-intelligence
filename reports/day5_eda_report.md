# Day 5 — EDA report

## 1. Univariate summary

| Feature | Mean | Median | Std | Min | Max |
|---|---|---|---|---|---|
| recency_days | 207.459 | 164.000 | 176.666 | 0.000 | 646.000 |
| frequency | 6.927 | 3.000 | 14.133 | 1.000 | 398.000 |
| monetary | 2453.160 | 740.730 | 11647.263 | -25111.090 | 446174.060 |
| return_rate | 0.039 | 0.000 | 0.126 | 0.000 | 1.000 |
| avg_basket_size | 18.615 | 8.889 | 84.688 | -16.000 | 3255.075 |
| total_units | 1534.726 | 417.000 | 7702.740 | -1535.000 | 296049.000 |
| avg_order_value | 282.597 | 223.678 | 534.968 | -25111.090 | 11880.840 |
| historical_clv | 2453.160 | 740.730 | 11647.263 | -25111.090 | 446174.060 |
| engagement_score | 0.458 | 0.470 | 0.170 | 0.000 | 0.985 |
| frequency_trend | -0.022 | 0.000 | 0.413 | -7.000 | 6.000 |
| interpurchase_variance | 3476.673 | 261.838 | 9231.787 | 0.000 | 194064.500 |
| discount_ratio | 0.013 | 0.000 | 0.038 | 0.000 | 0.500 |
| seasonal_concentration | 0.542 | 0.500 | 0.352 | 0.000 | 1.000 |

## 2. Correlation with target (churn)

| Feature | Corr with churn |
|---|---|
| engagement_score | -0.5072 |
| recency_days | +0.4472 |
| seasonal_concentration | +0.3792 |
| frequency | -0.2695 |
| monetary | -0.1464 |
| historical_clv | -0.1464 |
| total_units | -0.1244 |
| return_rate | +0.0882 |
| discount_ratio | -0.0826 |
| avg_order_value | -0.0655 |
| frequency_trend | -0.0136 |
| avg_basket_size | +0.0099 |
| interpurchase_variance | -0.0005 |

## 3. Multicollinearity (VIF)

| Feature | VIF |
|---|---|
| monetary | 1000799917193443.50 |
| historical_clv | 1000799917193443.50 |
| engagement_score | 24.90 |
| recency_days | 13.64 |
| total_units | 6.17 |
| seasonal_concentration | 3.60 |
| frequency | 2.89 |
| avg_basket_size | 1.74 |
| return_rate | 1.57 |
| avg_order_value | 1.33 |
| discount_ratio | 1.10 |
| interpurchase_variance | 1.05 |
| frequency_trend | 1.01 |

**Interpretation.** VIF > 5 indicates potential multicollinearity; VIF > 10 indicates severe. Features with high VIF may be kept for tree-based models (which are robust to collinearity) but should be flagged for linear models (Logistic Regression).
