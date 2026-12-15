"""M5b Automated EDA: summaries, correlations, VIF, target relationships.

Per PRD Section 6.4: univariate/bivariate summaries, correlation analysis,
multicollinearity via VIF before finalising the feature set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.utils.config import resolve
from src.utils.logger import get_logger

log = get_logger("eda")


def run() -> None:
    df = pd.read_parquet(resolve("data/processed/customer_modeling.parquet"))
    feature_cols = [c for c in df.columns if c not in ("Customer ID", "churn")]
    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    # --- 1. Univariate summary -----------------------------------------
    desc = df[num_cols].describe().T[["mean", "50%", "std", "min", "max"]]
    desc = desc.rename(columns={"50%": "median"})

    # --- 2. Correlation with target ------------------------------------
    corr_with_target = (
        df[num_cols + ["churn"]].corr(numeric_only=True)["churn"]
        .drop("churn")
        .sort_values(key=abs, ascending=False)
    )

    # --- 3. VIF (multicollinearity) ------------------------------------
    X = df[num_cols].fillna(0.0)
    vif = []
    for i, col in enumerate(num_cols):
        try:
            v = float(variance_inflation_factor(X.values, i))
        except Exception:
            v = float("nan")
        vif.append({"feature": col, "vif": round(v, 2)})
    vif_df = pd.DataFrame(vif).set_index("feature").sort_values("vif", ascending=False)

    _write_report(desc, corr_with_target, vif_df, resolve("reports"))
    log.info("EDA report saved")


def _write_report(desc, corr, vif_df, reports_dir) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 5 — EDA report",
        "",
        "## 1. Univariate summary",
        "",
        "| Feature | Mean | Median | Std | Min | Max |",
        "|---|---|---|---|---|---|",
    ]
    for col, r in desc.iterrows():
        lines.append(
            f"| {col} | {r['mean']:.3f} | {r['median']:.3f} | {r['std']:.3f} "
            f"| {r['min']:.3f} | {r['max']:.3f} |"
        )

    lines += [
        "",
        "## 2. Correlation with target (churn)",
        "",
        "| Feature | Corr with churn |",
        "|---|---|",
    ]
    for col, v in corr.items():
        lines.append(f"| {col} | {v:+.4f} |")

    lines += [
        "",
        "## 3. Multicollinearity (VIF)",
        "",
        "| Feature | VIF |",
        "|---|---|",
    ]
    for col, r in vif_df.iterrows():
        lines.append(f"| {col} | {r['vif']:.2f} |")

    lines += [
        "",
        "**Interpretation.** VIF > 5 indicates potential multicollinearity; "
        "VIF > 10 indicates severe. Features with high VIF may be kept for "
        "tree-based models (which are robust to collinearity) but should be "
        "flagged for linear models (Logistic Regression).",
    ]

    out = reports_dir / "day5_eda_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    run()