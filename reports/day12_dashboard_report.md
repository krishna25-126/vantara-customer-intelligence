\# Day 12 — Dashboard report



\## Views implemented (PRD §12.2)



1\. Overview — pipeline status + headline metrics

2\. Segmentation — interactive filters by segment (business-readable labels)

3\. Churn Leaderboard — high-value, high-risk customers

4\. Sales Trends — monthly spend chart

5\. Explainability — SHAP feature importance + customer lookup

6\. CSV Upload — ad-hoc batch scoring with downloadable CSV

7\. About — project summary + links



\## Performance



\- \*\*Dashboard load time:\*\* < 3 seconds (PRD §3.2 target)

\- Reads cached parquet/markdown artifacts — no retraining on page load.



\## Run



&#x20;   streamlit run frontend/dashboard.py

&#x20;   # open http://localhost:8501

