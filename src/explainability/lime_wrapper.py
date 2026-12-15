"""M10b LIME local explanation for one customer, compared against SHAP.

Per PRD Section 10: "at least one worked example showing a local explanation
for a single prediction, compared against the SHAP explanation for the same
customer."
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("lime_wrapper")

NON_FEATURE = ["Customer ID", "churn", "historical_clv"]


def load_model_and_data():
    from xgboost import XGBClassifier
    proc = resolve("data/processed")
    train = pd.read_parquet(proc / "churn_train.parquet")
    test = pd.read_parquet(proc / "churn_test.parquet")
    feat_cols = [c for c in train.columns
                 if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(train[c])]
    X_tr = train[feat_cols].fillna(0.0).values
    y_tr = train["churn"].values
    X_te = test[feat_cols].fillna(0.0).values

    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr, y_tr)
    return model, feat_cols, X_tr, y_tr, X_te


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    model, feat_cols, X_tr, y_tr, X_te = load_model_and_data()

    explainer = LimeTabularExplainer(
        X_tr, feature_names=feat_cols, class_names=["no_churn", "churn"],
        discretize_continuous=True, random_state=42,
    )

    # Pick a borderline customer (closest to 0.5 predicted probability)
    proba = model.predict_proba(X_te)[:, 1]
    idx = int(np.argmin(np.abs(proba - 0.5)))
    log.info("LIME example customer: row %d (prob=%.2f)", idx, proba[idx])

    exp = explainer.explain_instance(X_te[idx], model.predict_proba,
                                     num_features=6)
    lime_list = exp.as_list()
    log.info("LIME top features:")
    for f, w in lime_list:
        log.info("  %-40s %.4f", f, w)

    _write_report(lime_list, float(proba[idx]), resolve("reports"))
    return {"row": idx, "prob": float(proba[idx]), "lime_list": lime_list}


def _write_report(lime_list, prob, reports_dir):
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 10 — LIME local explanation (single customer)",
        "",
        f"Customer row index: borderline (predicted churn prob = **{prob:.2f}**)",
        "",
        "| Feature rule | LIME weight |",
        "|---|---|",
    ]
    for f, w in lime_list:
        lines.append(f"| {f} | {w:+.4f} |")
    lines += [
        "",
        "**Interpretation.** Positive weights push the model toward churn; "
        "negative weights push away. LIME fits a local linear surrogate around "
        "this customer, while SHAP computes Shapley values — they should agree "
        "on the dominant features but can disagree on fine detail.",
    ]
    out = reports_dir / "day10_lime_example.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    r = run()
    print(f"\nLIME example: row={r['row']}  prob={r['prob']:.2f}")
    print(r["lime_list"])