"""Day 2 tests: cleaning removes duplicates, flags defects, keeps returns."""
import pandas as pd
import pytest

from src.data.clean import load_raw, run
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def cleaned():
    return run()


def test_no_exact_duplicates(cleaned):
    assert not cleaned.duplicated().any()


def test_has_customer_id_is_boolean(cleaned):
    assert set(cleaned["has_customer_id"].unique()) <= {True, False}


def test_returns_are_kept_and_flagged(cleaned):
    # PRD §5.3: negative Quantity is a predictive signal, must not be dropped
    neg = cleaned["Quantity"] < 0
    assert neg.sum() > 0, "no return lines retained — PRD violation"
    assert (cleaned.loc[neg, "is_return"]).all()


def test_price_anomalies_flagged_not_dropped(cleaned):
    # zero/negative prices are flagged, not dropped
    bad = cleaned["Price"] <= 0
    assert bad.sum() > 0
    assert (cleaned.loc[bad, "is_price_anomaly"]).all()


def test_admin_stock_codes_flagged(cleaned):
    # Known admin codes should be flagged is_product_code=False
    admin = cleaned["StockCode"].astype(str).str.upper().isin(
        {"POST", "DOT", "M", "S", "BANK CHARGES"}
    )
    assert admin.sum() > 0, "no admin codes found — data or flag rule wrong"
    assert (~cleaned.loc[admin, "is_product_code"]).all()


def test_description_standardised(cleaned):
    # No leading/trailing whitespace after clean
    assert (cleaned["Description"] == cleaned["Description"].str.strip()).all()