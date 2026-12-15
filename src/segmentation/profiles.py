"""M9c Business-readable segment profiles.

Per PRD Section 9: "Each resulting segment must be given a business-readable
profile (e.g., 'high-frequency low-value', 'lapsed high-value', 'seasonal
gift shopper') with summary statistics."
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import resolve
from src.utils.logger import get_logger

log = get_logger("segmentation.profiles")


def classify_segment(profile: dict) -> str:
    """Turn a centroid's statistics into a readable label."""
    r = profile["recency_days"]
    f = profile["frequency"]
    m = profile["monetary"]
    if m < 100 and f < 3:
        return "One-and-done / low-value"
    if r > 300:
        return "Lapsed"
    if m > 2000 and f > 8:
        return "Whale"
    if m > 2000 and r > 150:
        return "Lapsed high-value"
    if f > 8 and m < 800:
        return "High-frequency low-value"
    if r < 60 and m > 800:
        return "Recent active high-value"
    if r < 60:
        return "Recent active"
    return "Mid-tier"


def run() -> pd.DataFrame:
    df = pd.read_parquet(resolve("data/processed/customer_segments.parquet"))

    rows = []
    for seg, g in df.groupby("segment_kmeans"):
        stats = {
            "segment": int(seg),
            "n_customers": len(g),
            "recency_days": float(g["recency_days"].mean()),
            "frequency": float(g["frequency"].mean()),
            "monetary": float(g["monetary"].mean()),
            "avg_order_value": float(g["avg_order_value"].mean()),
            "engagement_score": float(g["engagement_score"].mean()),
        }
        stats["label"] = classify_segment(stats)
        rows.append(stats)

    profiles = pd.DataFrame(rows).sort_values("monetary", ascending=False)

    # Overwrite the saved segments table with the readable label merged back
    seg_map = profiles.set_index("segment")["label"].to_dict()
    df["segment_label"] = df["segment_kmeans"].map(seg_map)
    df.to_parquet(resolve("data/processed/customer_segments.parquet"), index=False)

    _write_report(profiles, resolve("reports"))
    return profiles


def _write_report(profiles: pd.DataFrame, reports_dir) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 9 — Segment profiles",
        "",
        "| Segment | Label | Customers | Recency | Frequency | Monetary | AOV | Engagement |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in profiles.iterrows():
        lines.append(
            f"| {r['segment']} | {r['label']} | {r['n_customers']:,} "
            f"| {r['recency_days']:.1f} | {r['frequency']:.1f} "
            f"| {r['monetary']:.0f} | {r['avg_order_value']:.1f} "
            f"| {r['engagement_score']:.3f} |"
        )
    lines += [
        "",
        "**Why these labels?** A label is useful only if it tells the Marketing "
        "team *what to do*. 'Lapsed high-value' triggers a win-back campaign; "
        "'High-frequency low-value' suggests a loyalty upsell; 'Whale' suggests "
        "concierge outreach. If you can't write a next action from the label, "
        "the label isn't useful.",
    ]
    out = reports_dir / "day9_segmentation_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    profiles = run()
    print("\nSegment profiles:")
    print(profiles.round(2).to_string(index=False))