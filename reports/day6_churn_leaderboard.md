# Day 6 — Classical churn classifier leaderboard

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.798 ± 0.008 | 0.816 | 0.744 | 0.799 | 0.734 | 0.765 |
| RandomForest | 0.795 ± 0.013 | 0.810 | 0.728 | 0.767 | 0.747 | 0.757 |
| XGBoost | 0.790 ± 0.015 | 0.799 | 0.737 | 0.754 | 0.796 | 0.774 |
| LightGBM | 0.786 ± 0.014 | 0.796 | 0.723 | 0.761 | 0.747 | 0.754 |
| KNN | 0.778 ± 0.013 | 0.790 | 0.724 | 0.755 | 0.760 | 0.758 |
| DecisionTree | 0.725 ± 0.007 | 0.726 | 0.703 | 0.753 | 0.710 | 0.731 |

**PRD target:** Churn ROC-AUC ≥ 0.80, churn recall ≥ 0.70.

**Why recall is prioritised.** Churn is the minority class; predicting 'no churn' always gives high accuracy but useless recall. The PRD §3.2 explicitly de-prioritises accuracy in favour of recall, F1 and ROC-AUC.

**Why CV-AUC is reported.** 5-fold stratified CV on the training set shows whether the test-set AUC is a lucky split or a genuine result. A large gap between CV and test AUC would signal overfitting.
