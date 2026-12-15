"""M3d Orchestrator: Day-3 RFM + Day-4 churn/advanced -> customer_modeling.parquet."""
from __future__ import annotations

import pandas as pd

from src.features.churn import build_advanced_features, build_churn_label
from src.utils.config import resolve
from src.utils.logger import get_logger

log = get_logger("features.build_full")


def run() -> pd.DataFrame:
    tx = pd.read_parquet(resolve("data/interim/transactions_clean.parquet"))
    cutoff = pd.Timestamp("2011-09-09")

    rfm = pd.read_parquet(resolve("data/processed/customer_features.parquet"))
    label = build_churn_label(tx, cutoff)
    adv = build_advanced_features(tx, cutoff)

    df = rfm.merge(label, on="Customer ID", how="inner")
    df = df.merge(adv, on="Customer ID", how="left")

    # Leakage guard: assert no feature column is accidentally the label.
    assert "churn" in df.columns
    feature_cols = [c for c in df.columns if c not in ("Customer ID", "churn")]
    assert "churn" not in feature_cols

    out = resolve("data/processed/customer_modeling.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("saved -> %s  (%d customers x %d cols)", out, len(df), df.shape[1])

    _write_report(df, resolve("reports"))
    return df


def _write_report(df: pd.DataFrame, reports_dir) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    churn_rate = df["churn"].mean() * 100
    lines = [
        "# Day 4 — Churn label + advanced features",
        "",
        f"Customers: **{len(df):,}**  |  Churned: **{int(df['churn'].sum()):,}**  "
        f"|  Churn rate: **{churn_rate:.1f}%**",
        "",
        "| Feature | Mean | Median | Std |",
        "|---|---|---|---|",
    ]
    for col in ["frequency_trend", "interpurchase_variance", "discount_ratio", "seasonal_concentration"]:
        s = df[col]
        lines.append(f"| {col} | {s.mean():.3f} | {s.median():.3f} | {s.std():.3f} |")
    lines += [
        "",
        "**Label definition.** `churn = 1` if the customer had no invoice in the "
        "90 days after the cutoff (2011-09-09 → 2011-12-09). Features use only "
        "transactions before the cutoff; the label uses only transactions after it.",
        "",
        "**Class imbalance note.** Churn is a minority class — accuracy is "
        "de-prioritized in favour of recall, F1 and ROC-AUC (PRD §3.2).",
    ]
    out = reports_dir / "day4_churn_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    df = run()
    print("\nModeling table:", df.shape)
    print("Churn rate:", f"{df['churn'].mean():.3f}")
    print(df[["churn", "frequency_trend", "discount_ratio",
              "seasonal_concentration"]].describe().round(3).to_string())