"""M3a RFM + historical CLV feature builders.

Point-in-time discipline (PRD Section 7):
  * Every feature for a customer at cutoff_date uses ONLY transactions with
    InvoiceDate < cutoff_date.
  * This is enforced by computing everything on a filtered frame.

Features produced (one row per Customer ID):
  * recency_days          : days since last purchase before cutoff
  * frequency             : number of distinct invoices
  * monetary              : total net spend (positive only, returns handled)
  * avg_order_value       : monetary / frequency
  * avg_basket_size       : mean units per invoice
  * return_rate           : returns lines / total lines
  * engagement_score      : composite of normalized R, F, M
  * historical_clv        : total net spend (simple historical CLV proxy)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger("rfm")


def filter_to_cutoff(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Return only transactions strictly BEFORE cutoff_date (leakage guard)."""
    dt = pd.to_datetime(df["InvoiceDate"])
    out = df[dt < cutoff].copy()
    log.info("cutoff %s -> kept %d of %d rows", cutoff.date(), len(out), len(df))
    return out


def build_customer_table(
    tx: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Build one row per Customer ID from pre-cutoff transactions only."""
    tx = tx[tx["has_customer_id"]].copy()
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])
    tx = tx[tx["InvoiceDate"] < cutoff]

    # Net spend per line: negative Quantity (returns) reduce spend.
    tx["line_spend"] = tx["Quantity"] * tx["Price"]

    g = tx.groupby("Customer ID")
    recency_days = (cutoff - g["InvoiceDate"].max()).dt.days
    frequency = g["Invoice"].nunique()
    monetary = g["line_spend"].sum()
    total_lines = g.size()
    return_lines = tx[tx["is_return"]].groupby("Customer ID").size().reindex(total_lines.index).fillna(0)
    total_units = g["Quantity"].sum()
    avg_basket_size = g["Quantity"].mean()

    out = pd.DataFrame({
        "recency_days": recency_days.astype(float),
        "frequency": frequency.astype(float),
        "monetary": monetary.astype(float),
        "return_rate": (return_lines / total_lines).fillna(0.0).astype(float),
        "avg_basket_size": avg_basket_size.astype(float),
        "total_units": total_units.astype(float),
    })
    out["avg_order_value"] = (out["monetary"] / out["frequency"]).replace([np.inf, -np.inf], np.nan)
    out["historical_clv"] = out["monetary"]  # simple historical proxy

    # Engagement score: min-max of R, F, M then weighted sum.
    # Lower recency is "more engaged", so invert it.
    def _norm(s: pd.Series) -> pd.Series:
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo) if hi > lo else s * 0

    eng = (
        0.40 * (1 - _norm(out["recency_days"]))
        + 0.35 * _norm(np.log1p(out["frequency"]))
        + 0.25 * _norm(np.log1p(out["monetary"].clip(lower=0)))
    )
    out["engagement_score"] = eng.round(4)

    out = out.reset_index()
    log.info("built customer table: %d customers x %d cols", len(out), out.shape[1])
    return out