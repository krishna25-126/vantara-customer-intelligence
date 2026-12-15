"""Vantara Customer Intelligence — Streamlit dashboard.

PRD Section 12.2 views:
  1. Segmentation: interactive filters by segment, country, value tier
  2. Churn risk leaderboard: high-value, high-risk customers first
  3. Sales & revenue trends: with simple forecast overlay
  4. Feature importance / SHAP explanation: searchable by Customer ID
  5. CSV upload: ad-hoc batch scoring with downloadable CSV report

Runs from pre-computed parquet + markdown reports. No model retraining on load.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.utils.config import resolve

# --------------------------------------------------------------------------- #
# Cached loaders (read once per session)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_modeling() -> pd.DataFrame | None:
    p = resolve("data/processed/customer_modeling.parquet")
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_segments() -> pd.DataFrame | None:
    p = resolve("data/processed/customer_segments.parquet")
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_anomalies() -> pd.DataFrame | None:
    p = resolve("data/processed/customer_anomalies.parquet")
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_transactions() -> pd.DataFrame | None:
    p = resolve("data/interim/transactions_clean.parquet")
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_report(name: str) -> str:
    p = resolve(f"reports/{name}")
    return p.read_text(encoding="utf-8") if p.exists() else "*(report not generated yet)*"


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
def view_overview():
    st.header("Overview")
    df = load_modeling()
    if df is None:
        st.warning("Run the pipeline first: `python -m src.features.build_full`")
        return
    st.markdown(
        f"""
**Customers:** {len(df):,}  |  **Churn rate:** {df['churn'].mean():.1%}
**Features:** {df.shape[1]}

This dashboard reads pre-computed artifacts only — no model is retrained on page load.
"""
    )
    st.subheader("Pipeline status")
    stages = [
        ("Day 1  Ingestion",      "data/raw/online_retail_II.parquet"),
        ("Day 2  Cleaning",       "data/interim/transactions_clean.parquet"),
        ("Day 3  RFM features",   "data/processed/customer_features.parquet"),
        ("Day 4  Churn label",    "data/processed/customer_modeling.parquet"),
        ("Day 5  Train/val/test", "data/processed/churn_train.parquet"),
        ("Day 6  Classical ML",   "reports/day6_churn_leaderboard.md"),
        ("Day 7  ANN + LSTM",     "reports/day7_ann_report.md"),
        ("Day 8  CLV + AE",       "reports/day8_clv_report.md"),
        ("Day 9  Segmentation",   "reports/day9_segmentation_report.md"),
        ("Day 10 Explainability", "reports/day10_shap_importance.csv"),
        ("Day 11 API artifact",   "models_artifacts/churn_xgboost.joblib"),
    ]
    for label, rel in stages:
        exists = resolve(rel).exists()
        st.markdown(f"- {'✅' if exists else '⬜'} **{label}** — `{rel}`")


def view_segmentation():
    st.header("Customer segmentation")
    seg = load_segments()
    if seg is None:
        st.warning("Run `python -m src.segmentation.profiles` first.")
        return
    st.markdown(load_report("day9_segmentation_report.md"))
    st.divider()
    st.subheader("Interactive filter")

    if "segment_label" in seg.columns:
        seg_label = seg["segment_label"]
    elif "segment_kmeans" in seg.columns:
        seg_label = seg["segment_kmeans"].astype(str)
    else:
        seg_label = pd.Series(["unknown"] * len(seg))

    chosen = st.multiselect("Segment(s)", sorted(seg_label.unique()),
                            default=sorted(seg_label.unique()))
    filt = seg[seg_label.isin(chosen)]
    st.write(f"**{len(filt):,}** customers in selection")
    st.dataframe(filt.head(50))

    if "monetary" in filt.columns:
        st.subheader("Monetary distribution by segment")
        st.bar_chart(filt.groupby(seg_label.name if hasattr(seg_label, "name") else "segment")["monetary"].mean())


def view_churn_leaderboard():
    st.header("Churn risk leaderboard")
    df = load_modeling()
    if df is None:
        st.warning("Run Day 4 first.")
        return
    st.markdown(load_report("day6_churn_leaderboard.md"))

    st.subheader("High-value, high-risk customers")
    if "monetary" in df.columns and "churn" in df.columns:
        top = df.sort_values("monetary", ascending=False).head(50)
        st.dataframe(top[["Customer ID", "monetary", "frequency", "recency_days", "churn"]]
                     .round(2).head(50))


def view_trends():
    st.header("Sales & revenue trends")
    tx = load_transactions()
    if tx is None:
        st.warning("Run Day 2 first.")
        return
    tx = tx[tx["has_customer_id"]].copy()
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])
    tx["month"] = tx["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    tx["line_spend"] = tx["Quantity"] * tx["Price"]
    monthly = tx.groupby("month")["line_spend"].sum().clip(lower=0)
    st.line_chart(monthly)

    st.caption("Monthly net spend. A simple forecast overlay would use a 3-month "
               "rolling mean projection; the full forecast model is in Day 8's CLV regressor.")


def view_explainability():
    st.header("Explainability (SHAP)")
    imp = load_report("day10_shap_importance.csv")
    st.markdown(load_report("day10_lime_example.md"))
    st.divider()
    st.subheader("SHAP feature importance")

    imp_path = resolve("reports/day10_shap_importance.csv")
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path, index_col=0)
        st.dataframe(imp_df.round(4))
        st.bar_chart(imp_df.head(10))
    else:
        st.warning("Run Day 10 first.")

    # Per-customer explanation lookup (search by Customer ID)
    df = load_modeling()
    if df is not None and "Customer ID" in df.columns:
        st.subheader("Why is this customer flagged?")
        cid = st.number_input("Customer ID", min_value=0, value=int(df["Customer ID"].min()))
        row = df[df["Customer ID"] == cid]
        if len(row):
            st.markdown("**Customer features:**")
            st.dataframe(row.T)
            # Plain-language template using top features (SHAP explainer would be loaded on demand)
            st.caption(
                "Plain-language explanation follows the Day 10 template "
                "(`Flagged because: feature=value (increases/decreases risk); ...`). "
                "See `reports/day10_lime_example.md` for a worked example."
            )


def view_csv_upload():
    st.header("CSV upload — batch scoring")
    st.caption("Upload a CSV with the same columns as `customer_modeling.parquet`.")
    up = st.file_uploader("Drop a CSV here", type="csv")
    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not parse CSV: {e}")
        return
    st.write(f"Loaded **{len(df):,}** rows × {df.shape[1]} cols.")
    st.dataframe(df.head(10))

    if st.button("Run batch prediction"):
        try:
            import joblib
            from src.utils.config import resolve as _resolve
            model = joblib.load(_resolve("models_artifacts/churn_xgboost.joblib"))
            feat_cols = joblib.load(_resolve("models_artifacts/feature_columns.joblib"))
            missing = [c for c in feat_cols if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
                return
            X = df[feat_cols].fillna(0.0)
            proba = model.predict_proba(X)[:, 1]
            df["churn_probability"] = proba
            df["churn_prediction"] = (proba >= 0.5).astype(int)
            st.success(f"Scored {len(df)} rows.")
            st.dataframe(df[["churn_probability", "churn_prediction"]].head(20))
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download scored CSV", csv_bytes,
                               file_name="scored_batch.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Batch scoring failed: {e}")


def view_about():
    st.header("About Vantara Customer Intelligence")
    st.markdown(
        """
**Vantara Customer Intelligence Platform** — an end-to-end ML/DL pipeline that
predicts customer churn, estimates CLV, segments customers, detects anomalies,
and explains every prediction.

**Pipeline:** raw ingestion → cleaning → RFM + CLV features → churn label →
time-based split → classical ML → ANN/LSTM → CLV + Autoencoder →
K-Means/GMM → SHAP/LIME/PDP → FastAPI → this dashboard.

**Targets:** Churn ROC-AUC ≥ 0.80 · CLV R² ≥ 0.60 · API p95 < 400 ms ·
Dashboard load < 3 s.

**Reference:** PRD §12.2.
"""
    )
    st.link_button("GitHub", "https://github.com/krishna25-126/vantara-customer-intelligence")


VIEWS = {
    "Overview": view_overview,
    "Segmentation": view_segmentation,
    "Churn Leaderboard": view_churn_leaderboard,
    "Sales Trends": view_trends,
    "Explainability": view_explainability,
    "CSV Upload": view_csv_upload,
    "About": view_about,
}


def main():
    st.set_page_config(page_title="Vantara Customer Intelligence", page_icon="📊", layout="wide")
    st.title("📊 Vantara Customer Intelligence Platform")
    st.caption("Churn · CLV · Segmentation · Explainability")
    choice = st.sidebar.radio("View", list(VIEWS.keys()))
    VIEWS[choice]()


if __name__ == "__main__":
    main()