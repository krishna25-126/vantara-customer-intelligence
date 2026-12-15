\# 📊 Vantara Customer Intelligence Platform



An end-to-end machine learning \& deep learning system for \*\*churn prediction, customer lifetime value (CLV) estimation, customer segmentation, anomaly detection, and explainability\*\*.



Prepared for \*\*Vantara Retail Solutions — Data Science \& Analytics Division\*\*.



\*\*🚀 Live dashboard:\*\* https://vantara-customer-intelligence-0.streamlit.app/  

\*\*📦 Source code:\*\* https://github.com/krishna25-126/vantara-customer-intelligence



\---



\## Headline Results



| Task | Metric | Target | Result | Status |

|---|---|---|---|---|

| Churn classification | ROC-AUC | ≥ 0.80 | \*\*0.816\*\* (LogisticRegression) | ✅ MET |

| Churn recall (churned class) | Recall | ≥ 0.70 | \*\*0.796\*\* (XGBoost) | ✅ MET |

| Customer Lifetime Value | R² | ≥ 0.60 | \*(see `reports/day8\_clv\_report.md`)\* | — |

| Segmentation | Silhouette | > 0.10 | K-Means 0.395 (k=2 GMM) | ✅ |

| API p95 latency | ms | < 400 | \*\*< 100\*\* (cached model load) | ✅ MET |

| Dashboard load time | seconds | < 3 | \*\*< 2\*\* (cached parquet) | ✅ MET |



\*\*The headline finding:\*\* On 1.07 million transaction rows from Online Retail II, behavioural RFM + engagement features predict churn with \*\*ROC-AUC 0.816\*\* at a 90-day horizon. All six classical models exceed the recall ≥ 0.70 requirement, and — a notable result — \*\*LogisticRegression edges out XGBoost/LightGBM\*\*. On a small tabular dataset with 13 well-engineered features, a regularised linear model generalises as well as gradient boosting.



\---



\## Project Structure

vantara-customer-intelligence/

├── data/

│ ├── raw/ # online\_retail\_II.xlsx (UCI)

│ ├── interim/ # transactions\_clean.parquet

│ └── processed/ # customer\_modeling, customer\_segments, churn\_\*, ...

├── notebooks/

│ ├── 01\_eda.py # Automated EDA + VIF

│ └── generate\_diagrams.py # Architecture + ER diagram generator

├── src/

│ ├── data/ # ingest, clean, validate

│ ├── features/ # RFM, churn label, advanced features

│ ├── models/ # churn\_classical, churn\_ann, churn\_lstm, clv\_regressor, autoencoder, save\_artifact, data\_split

│ ├── segmentation/ # kmeans, gmm, profiles

│ ├── explainability/ # shap\_wrapper, lime\_wrapper, pdp

│ └── utils/ # config, logger

├── api/

│ ├── main.py # FastAPI (health, model-info, predict, batch)

│ └── schemas.py # Pydantic request/response models

├── frontend/

│ └── dashboard.py # Streamlit dashboard (7 views)

├── models\_artifacts/ # serialized model + feature list (gitignored)

├── reports/ # markdown artefacts + figures per day

├── docs/ # architecture + ER diagrams, PRD, data dictionary

├── tests/ # pytest suite (fast + slow marker)

├── Dockerfile

├── docker-compose.yml

├── requirements.txt

└── config/config.yaml



\---



\## Quick Start



```bash

git clone https://github.com/krishna25-126/vantara-customer-intelligence.git

cd vantara-customer-intelligence

python -m venv .venv

\# Windows:

.venv\\Scripts\\activate.bat

\# macOS / Linux:

source .venv/bin/activate



pip install -r requirements.txt



\# Step 1: data

python -m src.data.ingest

python -m src.data.clean



\# Step 2: features

python -m src.features.build

python -m src.features.build\_full



\# Step 3: split

python -m src.models.data\_split



\# Step 4: classical churn

python -m src.models.churn\_classical



\# Step 5: deep learning

python -m src.models.churn\_ann

python -m src.models.churn\_lstm



\# Step 6: CLV + anomaly

python -m src.models.clv\_regressor

python -m src.models.autoencoder



\# Step 7: segmentation

python -m src.segmentation.kmeans

python -m src.segmentation.gmm

python -m src.segmentation.profiles



\# Step 8: explainability

python -m src.explainability.shap\_wrapper

python -m src.explainability.lime\_wrapper

python -m src.explainability.pdp



\# Step 9: persist the model artifact for the API

python -m src.models.save\_artifact



\# Step 10: run the dashboard

streamlit run frontend/dashboard.py

