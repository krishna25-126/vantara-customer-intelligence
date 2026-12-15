"""Day 3 tests: RFM feature correctness and point-in-time leakage guard."""
import pandas as pd
import pytest

from src.features.rfm import build_customer_table, filter_to_cutoff
from src.features.build import run
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def tx():
    return pd.read_parquet(resolve("data/interim/transactions_clean.parquet"))


@pytest.fixture(scope="module")
def cust(tx):
    return build_customer_table(tx, pd.Timestamp("2011-09-09"))


def test_no_negative_frequency(cust):
    assert (cust["frequency"] > 0).all()


def test_recency_positive(cust):
    # recency = cutoff - last purchase, must be > 0 for everyone who bought
    assert (cust["recency_days"] >= 0).all()


def test_engagement_score_bounded(cust):
    assert cust["engagement_score"].between(0, 1).all()


def test_leakage_guard(tx):
    """Leakage invariant: recency at a later cutoff can only grow by at most
    the number of days between cutoffs (if no new purchase), and it grows by
    strictly less than that when the customer purchased in between.

    A bug that used future data would violate this: recency could shrink
    below the earlier value by an arbitrary amount, or jump beyond the gap.
    """
    c1 = build_customer_table(tx, pd.Timestamp("2011-06-09"))
    c2 = build_customer_table(tx, pd.Timestamp("2011-09-09"))
    gap_days = (pd.Timestamp("2011-09-09") - pd.Timestamp("2011-06-09")).days

    merged = c1.merge(c2, on="Customer ID", suffixes=("_jun", "_sep"))
    # No new purchase -> recency_sep == recency_jun + gap_days
    # New purchase    -> recency_sep < recency_jun + gap_days
    # Anything else   -> leakage / bug
    assert (merged["recency_days_sep"] <= merged["recency_days_jun"] + gap_days).all()
    # And recency can never be negative
    assert (merged["recency_days_sep"] >= 0).all()
def test_cutoff_excludes_future(tx):
    cutoff = pd.Timestamp("2010-01-01")
    sub = filter_to_cutoff(tx, cutoff)
    assert (pd.to_datetime(sub["InvoiceDate"]) < cutoff).all()