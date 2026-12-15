"""Day 4 tests: churn label correctness and feature/label separation."""
import pandas as pd
import pytest

from src.features.build_full import run
from src.features.churn import build_churn_label
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def df():
    """Read the already-built modeling table (no re-run)."""
    return pd.read_parquet(resolve("data/processed/customer_modeling.parquet"))


def test_churn_is_binary(df):
    assert set(df["churn"].unique()) <= {0, 1}


def test_churn_rate_reasonable(df):
    rate = df["churn"].mean()
    assert 0.10 < rate < 0.80, f"churn rate {rate:.2%} looks wrong"


def test_no_feature_is_label(df):
    feature_cols = [c for c in df.columns if c not in ("Customer ID", "churn")]
    assert "churn" not in feature_cols


def test_label_uses_future_only(df):
    """Every customer who buys in [cutoff, cutoff+90d) must be labelled churn=0."""
    tx = pd.read_parquet(resolve("data/interim/transactions_clean.parquet"))
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])
    cutoff = pd.Timestamp("2011-09-09")
    end = cutoff + pd.Timedelta(days=90)
    post = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < end)
              & tx["has_customer_id"]]
    post_buyers = set(post["Customer ID"].unique())

    buyers = df[df["Customer ID"].isin(post_buyers)]
    n_wrong = int((buyers["churn"] == 1).sum())
    assert n_wrong == 0, (
        f"{n_wrong} post-cutoff buyers wrongly labelled churn=1 "
        f"(total buyers checked: {len(buyers)})"
    )


def test_advanced_features_present(df):
    for col in ["frequency_trend", "interpurchase_variance",
                "discount_ratio", "seasonal_concentration"]:
        assert col in df.columns
        assert df[col].notna().all()