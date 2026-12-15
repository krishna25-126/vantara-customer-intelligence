# Day 8 — CLV regression leaderboard

| Model | MAE | RMSE | R² |
|---|---|---|---|
| RandomForest | 355.65 | 882.33 | 0.466 |
| Ridge | 379.73 | 1031.82 | 0.270 |
| XGBoost | 381.74 | 1128.46 | 0.126 |

**PRD target:** CLV R² ≥ 0.60. Best model: **RandomForest** at R² = **0.466** — MISSED.

**Target definition.** Forward CLV = total net spend in the 90 days after the cutoff (the same post-cutoff window used for the churn label). The historical_clv feature is excluded from the predictors so the model predicts forward value from behaviour, not from past spend trivially.
