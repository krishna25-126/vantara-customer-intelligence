"""M3b Orchestrator: load clean transactions, build RFM table, save processed."""
from __future__ import annotations

import pandas as pd

from src.features.rfm import build_customer_table
from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("features.build")


def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()

    tx_path = resolve("data/interim/transactions_clean.parquet")
    tx = pd.read_parquet(tx_path)
    log.info("loaded transactions: %s", tx.shape)

    # Cutoff: dataset ends 2011-12-09; use 2011-09-09 so there is a 90-day
    # horizon left for the churn label (no purchase in next 90 days).
    cutoff = pd.Timestamp("2011-09-09")
    cust = build_customer_table(tx, cutoff)

    # Save
    out = resolve("data/processed/customer_features.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    cust.to_parquet(out, index=False)
    log.info("saved -> %s  (%d customers x %d cols)", out, len(cust), cust.shape[1])

    _write_report(cust, cutoff, resolve("reports"))
    return cust


def _write_report(cust: pd.DataFrame, cutoff: pd.Timestamp, reports_dir) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 3 — RFM / CLV customer feature report",
        "",
        f"Cutoff date: **{cutoff.date()}**  |  Customers: **{len(cust):,}**",
        "",
        "| Feature | Mean | Median | Std |",
        "|---|---|---|---|",
    ]
    for col in ["recency_days", "frequency", "monetary", "avg_order_value",
                "avg_basket_size", "return_rate", "engagement_score", "historical_clv"]:
        s = cust[col]
        lines.append(f"| {col} | {s.mean():.2f} | {s.median():.2f} | {s.std():.2f} |")
    lines += [
        "",
        "**Leakage guard.** All features use only transactions with "
        f"`InvoiceDate < {cutoff.date()}`. The 90-day window after the cutoff "
        "(to 2011-12-09) is reserved for the churn label, computed separately "
        "in Day 4.",
    ]
    out = reports_dir / "day3_rfm_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    cust = run()
    print("\nCustomer features shape:", cust.shape)
    print(cust.describe().round(2).to_string())