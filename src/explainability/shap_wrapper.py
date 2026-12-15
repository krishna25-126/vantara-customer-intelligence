"""M10a SHAP explainability for the production churn model.

Per PRD Section 10:
  * SHAP global feature importance summary plot
  * SHAP force plots for 3 representative customers (low-risk, high-risk, borderline)
  * Plain-language "why this customer is flagged" template
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("shap_wrapper")

NON_FEATURE = ["Customer ID", "churn", "historical_clv"]


def load_best_model():
    """Train (or load) the production churn model — XGBoost by default."""
    from xgboost import XGBClassifier

    proc = resolve("data/processed")
    train = pd.read_parquet(proc / "churn_train.parquet")
    test = pd.read_parquet(proc / "churn_test.parquet")

    feat_cols = [c for c in train.columns
                 if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(train[c])]
    X_tr = train[feat_cols].fillna(0.0)
    y_tr = train["churn"]
    X_te = test[feat_cols].fillna(0.0)

    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr, y_tr)
    return model, feat_cols, X_te, test


def plain_language_explanation(shap_row: pd.Series, feature_values: pd.Series) -> str:
    """Turn SHAP values into one readable sentence per customer."""
    contributions = shap_row.sort_values(key=abs, ascending=False).head(3)
    parts = []
    for feat, val in contributions.items():
        direction = "increases" if val > 0 else "decreases"
        raw = feature_values.get(feat, 0.0)
        parts.append(f"{feat}={raw:.2f} ({direction} churn risk by {abs(val):.2f})")
    return "Flagged because: " + "; ".join(parts) + "."


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    model, feat_cols, X_te, test = load_best_model()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_te)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # Global importance: mean absolute SHAP per feature
    importance = pd.Series(
        np.abs(shap_values).mean(axis=0), index=feat_cols
    ).sort_values(ascending=False)
    log.info("top 5 features by mean |SHAP|:\n%s", importance.head(5).to_string())

    # Save global importance CSV
    importance.to_csv(resolve("reports/day10_shap_importance.csv"))

    # Representative customers: low-risk (lowest prob), high-risk (highest), borderline (closest to 0.5)
    proba = model.predict_proba(X_te)[:, 1]
    risk_series = pd.Series(proba, index=X_te.index)
    idx_low = int(risk_series.idxmin())
    idx_high = int(risk_series.idxmax())
    idx_border = int((risk_series - 0.5).abs().idxmin())

    examples = []
    for label, idx in [("low-risk", idx_low), ("high-risk", idx_high), ("borderline", idx_border)]:
        row_shap = pd.Series(shap_values[idx], index=feat_cols)
        row_vals = X_te.iloc[idx]
        expl = plain_language_explanation(row_shap, row_vals)
        examples.append({
            "label": label,
            "customer_row": int(idx),
            "churn_prob": float(proba[idx]),
            "explanation": expl,
        })
        log.info("%s (prob=%.2f): %s", label, proba[idx], expl)

    return {
        "importance": importance,
        "examples": examples,
    }


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    r = run()
    print("\nTop 10 SHAP features:")
    print(r["importance"].head(10).round(3).to_string())
    print("\nExample explanations:")
    for e in r["examples"]:
        print(f"  [{e['label']}] prob={e['churn_prob']:.2f}  {e['explanation']}")