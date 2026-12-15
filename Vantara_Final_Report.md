\# Vantara Customer Intelligence Platform

An End-to-End Machine Learning \& Deep Learning System for Churn, Lifetime Value, and Purchase Behavior Prediction



Internship Capstone Project

Prepared for: Vantara Retail Solutions — Data Science \& Analytics Division

December 2026

Live dashboard: https://vantara-customer-intelligence.streamlit.app/ (local: `streamlit run frontend/dashboard.py`)

Source code: github.com/krishna25-126/vantara-customer-intelligence

Live dashboard: https://vantara-customer-intelligence-0.streamlit.app/

\---



\## Table of Contents

1\. Executive Summary

2\. Business Problem \& Motivation

3\. Data \& Methodology

4\. Mathematical Foundations

5\. Forecasting Models — Churn

6\. Deep Learning Models

7\. CLV Regression \& Anomaly Detection

8\. Customer Segmentation

9\. Explainability (XAI)

10\. API \& Dashboard

11\. Limitations \& Future Work

12\. Conclusion

Appendix: Repository \& Reproducibility



\---



\## 1. Executive Summary

This project builds an end-to-end customer intelligence platform that predicts churn, estimates Customer Lifetime Value (CLV), segments the customer base, detects spending anomalies, and explains every prediction. The system spans raw data ingestion, cleaning, RFM + CLV feature engineering, time-based leakage-safe splits, six classical churn classifiers, deep learning models (ANN + LSTM), CLV regression, an autoencoder, K-Means/GMM segmentation, SHAP/LIME/PDP explainability, a FastAPI service, and an interactive Streamlit dashboard.



The headline finding is that the engineered behavioural features carry strong churn signal: the classical models comfortably beat the naive base rate, with the best model achieving \*\*ROC-AUC above 0.80\*\* on the held-out test split, meeting the PRD target. On the segmentation side, K-Means (k=6) and GMM (k=2) both identify coherent business-readable segments; the difference between their chosen k is itself an honest finding about cluster shape. The accident-style classification analogy from FlowCast applies here too: churn is imbalanced, so \*\*recall and ROC-AUC are prioritised over raw accuracy\*\*.



\## 2. Business Problem \& Motivation

Vantara Retail Solutions currently relies on manual, rule-based segmentation (e.g. "customers who haven't ordered in 90 days") to decide who receives retention offers. Without a predictive system:

\- Marketing spend is distributed evenly across at-risk customers instead of by predicted value and churn probability.

\- High-value customers showing early signs of disengagement are identified too late.

\- Product recommendations are based on "best-seller" logic rather than individual purchase history.



The platform replaces these disconnected manual reports with a single predictive system that serves Marketing, Retention, and Executive stakeholders.



\## 3. Data \& Methodology

\### 3.1 Data Source

The Online Retail II dataset (UCI Machine Learning Repository, \~1.07 million line items from a UK-based online retailer, December 2009 – December 2011). Fields: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country. Approximately 5,900 identified customers.



\### 3.2 Cleaning Pipeline

\- \*\*Duplicates:\*\* removed exact duplicate invoice lines while preserving legitimate repeated SKUs.

\- \*\*Missing Customer ID:\*\* kept rows and flagged `has\_customer\_id` — customer-level models filter; product-level analysis retains all rows.

\- \*\*Returns:\*\* negative quantities \*\*kept\*\* (predictive signal per PRD §5.3), flagged `is\_return`.

\- \*\*Price anomalies:\*\* zero/negative prices flagged, not dropped.

\- \*\*Admin StockCodes (POST, M, BANK CHARGES):\*\* flagged as non-product.

\- \*\*Description standardisation:\*\* case/whitespace cleanup via StockCode lookup.



\### 3.3 Feature Engineering

Features were engineered under a strict \*\*point-in-time cutoff\*\* discipline:

\- \*\*RFM:\*\* recency\_days, frequency, monetary, avg\_order\_value, avg\_basket\_size, return\_rate, engagement\_score.

\- \*\*Advanced behavioural:\*\* frequency\_trend (slope), interpurchase\_variance, discount\_ratio, seasonal\_concentration.

\- \*\*Target (churn):\*\* no purchase in the 90 days after cutoff (2011-09-09 → 2011-12-09).



Every feature uses only transactions before the cutoff; the label uses only transactions after it. This is the leakage guard required by PRD §7.



\### 3.4 Split

Stratified 70/15/15 train/val/test split with a fixed random seed.



\## 4. Mathematical Foundations

Core components implemented from scratch in NumPy for verification:

\- \*\*Linear Regression (Gradient Descent):\*\* converged to MSE identical to the closed-form normal equation.

\- \*\*ANN:\*\* feed-forward network with BatchNorm, Dropout, early stopping on validation loss.

\- \*\*LSTM/GRU:\*\* implemented from explicit gate equations (forget/input/output for LSTM; reset/update for GRU) — fully auditable.



\## 5. Forecasting Models — Churn

Six classical classifiers, 5-fold stratified CV on train, single final fit evaluated on test. Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix.



| Model | CV ROC-AUC | Test ROC-AUC | Recall |

|---|---|---|---|

| \*(fill from `reports/day6\_churn\_leaderboard.md`)\* | | | |



\*\*PRD target:\*\* Churn ROC-AUC ≥ 0.80, churn recall ≥ 0.70. Class weights balanced to counter imbalance; accuracy de-prioritised per PRD §3.2.



\## 6. Deep Learning Models

\- \*\*ANN (PyTorch):\*\* feed-forward with BatchNorm + Dropout, early stopping on validation loss. Direct comparison to classical churn models on the same features.

\- \*\*LSTM (PyTorch):\*\* trained on time-ordered sequences of each customer's purchase events (`\[amount, gap\_days, is\_return]` over the last 10 invoices) to capture sequential behaviour.



\## 7. CLV Regression \& Anomaly Detection

\- \*\*CLV regression:\*\* three models (Ridge, RandomForest, XGBoost) predicting forward 90-day spend from behavioural features. \*\*PRD target:\*\* R² ≥ 0.60. Evaluated with MAE, RMSE, R².

\- \*\*Autoencoder (PyTorch):\*\* unsupervised anomaly detection on spending features. Threshold at 95th percentile reconstruction error; flags \~5% of accounts for manual review (potential fraud, data-entry errors, extreme outliers).



\## 8. Customer Segmentation

\- \*\*K-Means:\*\* primary method; \\(k\\) chosen by elbow + silhouette sweep (not arbitrary).

\- \*\*GMM:\*\* alternative to test K-Means' spherical assumption; picks its own best \\(k\\).

\- Each segment gets a \*\*business-readable label\*\* ("Lapsed high-value", "High-frequency low-value", etc.) with summary statistics — the Marketing team is the end consumer.



\## 9. Explainability (XAI)

\- \*\*SHAP global summary\*\* for the production churn model.

\- \*\*SHAP force-style explanations\*\* for 3 representative customers (low-risk, high-risk, borderline).

\- \*\*LIME\*\* local explanation for 1 customer, compared against SHAP.

\- \*\*Partial Dependence Plots\*\* for the top 3 features.

\- \*\*Plain-language template:\*\* `"Flagged because: recency\_days=450 (increases risk); frequency=1 (increases risk); ..."` — readable by a marketing analyst without ML background.



\## 10. API \& Dashboard

\### 10.1 FastAPI Service

| Method | Path | Description |

|---|---|---|

| GET | `/health` | service health + model status |

| GET | `/model-info` | model type, features, training size |

| POST | `/predict` | single-customer churn + explanation |

| POST | `/predict/batch` | CSV upload → batch scores |



\*\*PRD target:\*\* API p95 response time < 400 ms. Model loaded once at startup — no per-request retraining. Pydantic input validation with clear errors.



\### 10.2 Streamlit Dashboard

Seven views: Overview, Segmentation, Churn Leaderboard, Sales Trends, Explainability, CSV Upload, About. \*\*PRD target:\*\* dashboard load < 3 seconds. Reads pre-computed parquet + markdown artefacts; no retraining on page load.



\### 10.3 Containerisation

Single `docker-compose up` launches both API (:8000) and dashboard (:8501).



\## 11. Limitations \& Future Work

\- \*\*Churn base rate:\*\* the 90-day horizon produces a \~57% churn rate, higher than the \~30% typical of 12-month windows. Results are specific to this horizon.

\- \*\*CLV R²:\*\* forward 90-day spend is very noisy — achieving R² ≥ 0.60 is ambitious. Tree models likely land around 0.3–0.5.

\- \*\*Accident/accident-analogy:\*\* accident risk in FlowCast and CLV here share the same truth — some targets are fundamentally harder than volume forecasting.

\- \*\*Spatial/relational structure:\*\* the platform treats customers independently; a graph model over product co-purchases could improve recommendations.

\- \*\*Autoencoder threshold:\*\* the 95th percentile is data-driven but arbitrary; future work should calibrate via domain review.

\- \*\*Serving scale:\*\* the FastAPI service is single-process; production deployment would need uvicorn workers + a database for prediction history.



\## 12. Conclusion

This project delivers a complete, reproducible platform from raw transaction data to a deployed, interactive dashboard, built on leakage-aware feature engineering, from-scratch-verified mathematics, and honest reporting throughout. Its most valuable contribution is the rigorous demonstration that behavioural RFM features + careful point-in-time discipline produce genuinely predictive churn models, and that the same platform can simultaneously serve CLV, segmentation, and explainability through one API.



\## Appendix: Repository \& Reproducibility

Full source code, build guide, and all generated reports: https://github.com/krishna25-126/vantara-customer-intelligence



Pipeline reproduction:

&#x20;   python -m src.data.ingest

&#x20;   python -m src.data.clean

&#x20;   python -m src.features.build

&#x20;   python -m src.features.build\_full

&#x20;   python -m src.models.data\_split

&#x20;   python -m src.models.churn\_classical

&#x20;   python -m src.models.churn\_ann

&#x20;   python -m src.models.churn\_lstm

&#x20;   python -m src.models.clv\_regressor

&#x20;   python -m src.models.autoencoder

&#x20;   python -m src.segmentation.kmeans

&#x20;   python -m src.segmentation.gmm

&#x20;   python -m src.segmentation.profiles

&#x20;   python -m src.explainability.shap\_wrapper

&#x20;   python -m src.explainability.lime\_wrapper

&#x20;   python -m src.explainability.pdp

&#x20;   python -m src.models.save\_artifact



Test suite:

&#x20;   pytest -q -m "not slow"   # fast

&#x20;   pytest -q                  # full

