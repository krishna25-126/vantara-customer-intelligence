"""M3c Churn label + advanced behavioral features (PRD Section 7).

Churn definition (PRD Section 5.1): "Churn label (no purchase in the next
90 days)". We compute it from the window AFTER the cutoff:
  * features:  InvoiceDate <  cutoff  (2011-09-09)
  * label:     InvoiceDate >= cutoff  (2011-09-09 .. 2011-12-09)

This strict before/after split is the leakage guard: the label is derived
from data the feature table never sees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger("churn")


def build_churn_label(tx: pd.DataFrame, cutoff: pd.Timestamp, horizon_days: int = 90) -> pd.DataFrame:
    """Return DataFrame with Customer ID -> churn (1 = no purchase in next 90 days)."""
    tx = tx[tx["has_customer_id"]].copy()
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])

    # Window after the cutoff, bounded by cutoff + horizon.
    end = cutoff + pd.Timedelta(days=horizon_days)
    window = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < end)]
    buyers = set(window["Customer ID"].unique())

    customers = pd.Series(tx.loc[tx["InvoiceDate"] < cutoff, "Customer ID"].unique(), name="Customer ID")
    label = pd.DataFrame({"Customer ID": customers})
    label["churn"] = (~label["Customer ID"].isin(buyers)).astype(int)
    log.info("churn label: %d customers, %d churned (%.1f%%)",
             len(label), int(label["churn"].sum()), label["churn"].mean() * 100)
    return label


def build_advanced_features(tx: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Advanced behavioral features from pre-cutoff transactions only."""
    tx = tx[tx["has_customer_id"]].copy()
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])
    tx = tx[tx["InvoiceDate"] < cutoff]
    tx["month"] = tx["InvoiceDate"].dt.to_period("M")
    tx["line_spend"] = tx["Quantity"] * tx["Price"]

    rows = []
    for cid, g in tx.groupby("Customer ID"):
        # --- frequency trend: slope of monthly invoice counts ---
        monthly = g.groupby("month")["Invoice"].nunique()
        if len(monthly) >= 2:
            x = np.arange(len(monthly))
            y = monthly.values.astype(float)
            slope = np.polyfit(x, y, 1)[0]
        else:
            slope = 0.0

        # --- interpurchase variance: variance of days between invoices ---
        dates = g.groupby("Invoice")["InvoiceDate"].min().sort_values()
        gaps = dates.diff().dt.days.dropna()
        interp_var = float(gaps.var()) if len(gaps) >= 2 else 0.0

        # --- discount ratio: fraction of lines below StockCode median price ---
        med = g.groupby("StockCode")["Price"].transform("median")
        discount_ratio = float((g["Price"] < med).mean())

        # --- seasonal concentration: Herfindahl of monthly spend ---
        spend_by_month = g.groupby("month")["line_spend"].sum().clip(lower=0)
        total = spend_by_month.sum()
        if total > 0:
            shares = spend_by_month / total
            hhi = float((shares ** 2).sum())
        else:
            hhi = 0.0

        rows.append({
            "Customer ID": cid,
            "frequency_trend": slope,
            "interpurchase_variance": interp_var,
            "discount_ratio": discount_ratio,
            "seasonal_concentration": hhi,
        })

    out = pd.DataFrame(rows)
    log.info("advanced features: %d customers x %d cols", len(out), out.shape[1])
    return out