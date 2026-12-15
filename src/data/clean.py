"""M2b Cleaning: dedupe, returns handling, price quarantine, stock code filter,
description standardisation, and customer-ID flagging.

Per PRD Section 6.2 and 5.3:
  * Missing Customer ID      -> keep but flag has_customer_id
  * Exact duplicate invoice lines -> drop
  * Negative Quantity (returns)   -> KEEP (predictive signal), but flag is_return
  * Zero/negative Price          -> quarantine (flag is_price_anomaly)
  * Admin StockCodes (POST etc.) -> flag is_product_code
  * Description case/whitespace  -> standardised via StockCode-keyed lookup
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import resolve
from src.utils.logger import get_logger
from src.data.validate import validate

log = get_logger("clean")

# Administrative codes per UCI documentation and the PRD's §5.3 note.
ADMIN_STOCK_CODES = {
    "POST", "DOT", "M", "S", "BANK CHARGES",
    "AMAZONFEE", "D", "CRUK", "C2", "PADS",
}


def load_raw() -> pd.DataFrame:
    path = resolve("data/raw/online_retail_II.parquet")
    df = pd.read_parquet(path)
    log.info("loaded raw: %s", df.shape)
    return df


def clean_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise Description text using the StockCode->mode(description) map."""
    df = df.copy()
    desc = df["Description"].fillna("").astype(str).str.strip()
    df["Description"] = desc
    # Case + whitespace standardisation already via strip; lower for matching
    key = df["StockCode"].astype(str) + "|" + df["Description"].str.lower()
    # Per-StockCode mode description (for the rare missing/typo cases)
    mode_map = (
        df[df["Description"] != ""]
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.value_counts().idxmax())
        .to_dict()
    )
    df["Description"] = df.apply(
        lambda r: mode_map.get(r["StockCode"], r["Description"]) if r["Description"] == "" else r["Description"],
        axis=1,
    )
    return df


def run():
    df = load_raw()
    validate(df)   # fail loudly if the raw data is malformed

    stats = {"rows_in": len(df)}

    # --- 1. Flag missing Customer ID ------------------------------------
    df["has_customer_id"] = df["Customer ID"].notna()
    stats["rows_missing_customer_id"] = int((~df["has_customer_id"]).sum())
    log.info("missing Customer ID: %d (%.1f%%)",
             stats["rows_missing_customer_id"],
             (1 - df["has_customer_id"].mean()) * 100)

    # --- 2. Deduplicate exact invoice lines -----------------------------
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    stats["duplicates_dropped"] = before - len(df)
    log.info("duplicates dropped: %d", stats["duplicates_dropped"])

    # --- 3. Returns / cancellations: KEEP but flag ----------------------
    df["is_return"] = df["Quantity"] < 0
    stats["return_lines"] = int(df["is_return"].sum())
    log.info("return/cancellation lines: %d (%.2f%%)",
             stats["return_lines"], df["is_return"].mean() * 100)

    # --- 4. Price anomalies: flag (do not delete) -----------------------
    df["is_price_anomaly"] = df["Price"] <= 0
    stats["price_anomalies"] = int(df["is_price_anomaly"].sum())
    log.info("price anomalies (<=0): %d", stats["price_anomalies"])

    # --- 5. StockCode admin filter --------------------------------------
    df["is_product_code"] = ~df["StockCode"].astype(str).str.upper().isin(ADMIN_STOCK_CODES)
    stats["non_product_lines"] = int((~df["is_product_code"]).sum())
    log.info("non-product admin codes flagged: %d", stats["non_product_lines"])

    # --- 6. Description standardisation --------------------------------
    df = clean_descriptions(df)
    stats["rows_after_clean"] = len(df)

    # --- 7. Save --------------------------------------------------------
    out = resolve("data/interim/transactions_clean.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("saved -> %s  (%d rows x %d cols)", out, len(df), df.shape[1])

    _write_report(stats, df, resolve("reports"))
    return df


def _write_report(stats: dict, df: pd.DataFrame, reports_dir) -> None:
    reports_dir = reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 2 — Data cleaning report (Online Retail II)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Rows in | {stats['rows_in']:,} |",
        f"| Rows after clean | {stats['rows_after_clean']:,} |",
        f"| Missing Customer ID | {stats['rows_missing_customer_id']:,} |",
        f"| Exact duplicates dropped | {stats['duplicates_dropped']:,} |",
        f"| Return/cancellation lines (kept, flagged) | {stats['return_lines']:,} |",
        f"| Price anomalies <=0 (kept, flagged) | {stats['price_anomalies']:,} |",
        f"| Admin StockCodes (flagged) | {stats['non_product_lines']:,} |",
        "",
        "**Design choices.** Missing Customer IDs are kept but flagged so the",
        "customer-level pipeline can filter them while the product-level analysis",
        "retains the rows. Return lines are *kept* per PRD §5.3 because return",
        "behavior is itself a predictive signal; they are flagged, not deleted.",
        "Price anomalies are flagged rather than dropped for the same reason.",
    ]
    out = reports_dir / "day2_cleaning_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    df = run()
    print("\nCleaned shape:", df.shape)
    print("\nNew flag columns:")
    for c in ["has_customer_id", "is_return", "is_price_anomaly", "is_product_code"]:
        print(f"  {c:20s} positive = {int(df[c].sum()):,}")