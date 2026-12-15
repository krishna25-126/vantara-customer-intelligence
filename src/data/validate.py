"""M2a Validation: schema, null-rate, and date-range checks that fail loudly.

Per PRD Section 6.2: "Implement automated data validation checks (schema checks,
null-rate thresholds, date-range checks) that run before the feature engineering
stage and fail loudly if violated."
"""
from __future__ import annotations

import pandas as pd

from src.utils.logger import get_logger

log = get_logger("validate")

REQUIRED_COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]


def validate(df: pd.DataFrame) -> None:
    """Raise AssertionError with a clear message on any violation."""
    # 1. Schema: required columns present
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    assert not missing, f"Missing required columns: {missing}"

    # 2. Row count: expect the full Online Retail II dataset
    assert len(df) > 1_000_000, f"Row count too low: {len(df):,} (expected ~1.07M)"

    # 3. Date range: 2009-12-01 to 2011-12-09
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    bad_dates = int(dates.isna().sum())
    assert bad_dates == 0, f"{bad_dates} unparseable InvoiceDate values"
    assert dates.min() >= pd.Timestamp("2009-12-01"), f"Date before range: {dates.min()}"
    assert dates.max() <= pd.Timestamp("2011-12-10"), f"Date after range: {dates.max()}"

    # 4. Null-rate thresholds (documented, not silent)
    null_rates = df.isna().mean()
    # Customer ID is expected to be ~25% missing per UCI docs; don't fail on it.
    # Description is ~0.5% missing.
    assert null_rates["Customer ID"] < 0.30, f"Customer ID null rate {null_rates['Customer ID']:.1%} too high"
    assert null_rates["Description"] < 0.01, f"Description null rate {null_rates['Description']:.1%} too high"
    assert null_rates["StockCode"] < 0.001, f"StockCode null rate {null_rates['StockCode']:.1%} too high"
    assert null_rates["Invoice"] < 0.001, f"Invoice null rate {null_rates['Invoice']:.1%} too high"

    # 5. Domain sanity: Quantity and Price are numeric
    assert pd.api.types.is_numeric_dtype(df["Quantity"]), "Quantity is not numeric"
    assert pd.api.types.is_numeric_dtype(df["Price"]), "Price is not numeric"

    log.info("Validation passed: %d rows, %s -> %s", len(df), dates.min().date(), dates.max().date())