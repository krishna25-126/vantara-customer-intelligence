"""M10c Partial Dependence Plots for the top SHAP features.

Per PRD Section 10: "Partial Dependence Plots for the two or three most
influential features (typically recency and frequency) to show the direction
and shape of their effect on predicted churn probability."
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.inspection import partial_dependence, PartialDependenceDisplay

from src.utils.config import resolve
from src.utils.logger import get_logger
from src.explainability.shap_wrapper import load_best_model

log = get_logger("pdp")


def run(cfg: dict | None = None) -> None:
    model, feat_cols, X_te, _ = load_best_model()

    # Load top features from SHAP importance
    imp_path = resolve("reports/day10_shap_importance.csv")
    if imp_path.exists():
        top = pd.read_csv(imp_path, index_col=0).iloc[:3].index.tolist()
        top = [f for f in top if f in feat_cols]
    else:
        top = ["recency_days", "frequency", "monetary"]

    log.info("PDP features: %s", top)

    fig, ax = plt.subplots(figsize=(6 * len(top), 4))
    PartialDependenceDisplay.from_estimator(
        model, X_te, features=top, kind="average", ax=ax,
    )
    fig.suptitle("Partial Dependence — top 3 churn features")
    fig.tight_layout()
    out = resolve("reports/figures/day10_pdp.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    run()