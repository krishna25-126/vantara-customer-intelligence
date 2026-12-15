"""M6 Classical churn classifiers: LogReg, DecisionTree, RF, XGBoost, LightGBM, KNN.

Per PRD Section 8.1 and 8.3:
  * 5-fold stratified cross-validation on the training set
  * Single final fit on train, evaluated once on the test set
  * Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
  * Class weighting to handle churn imbalance

Features are the numeric + encoded categorical columns from customer_modeling.
Scalers fit on train ONLY (per PRD Section 6.3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("churn_classical")

NON_FEATURE = ["Customer ID", "churn"]


def load_splits(cfg: dict):
    proc = resolve(cfg["paths"]["processed_dir"])
    train = pd.read_parquet(proc / "churn_train.parquet")
    val = pd.read_parquet(proc / "churn_val.parquet")
    test = pd.read_parquet(proc / "churn_test.parquet")
    return train, val, test


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c not in NON_FEATURE]
    # Keep only numeric features (Day 3-4 built numeric features)
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def build_models(seed: int) -> dict:
    """Return a dict of model_name -> sklearn-compatible estimator."""
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=seed
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            n_jobs=-1, random_state=seed,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=seed, n_jobs=-1, verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            class_weight="balanced", random_state=seed, n_jobs=-1, verbosity=-1,
        ),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=15, weights="distance"),
        ),
    }


def eval_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]
    train, val, test = load_splits(cfg)

    feature_cols = get_feature_cols(train)
    X_tr, y_tr = train[feature_cols].fillna(0.0), train["churn"]
    X_te, y_te = test[feature_cols].fillna(0.0), test["churn"]
    log.info("features: %d | train=%d test=%d", len(feature_cols), len(X_tr), len(X_te))

    # 5-fold stratified CV on training set
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    models = build_models(seed)
    rows = []
    for name, model in models.items():
        cv = cross_val_score(model, X_tr, y_tr, cv=skf, scoring="roc_auc", n_jobs=-1)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else y_pred.astype(float)
        m = eval_metrics(y_te, y_pred, y_proba)
        rows.append({
            "model": name,
            "cv_roc_auc_mean": float(cv.mean()),
            "cv_roc_auc_std": float(cv.std()),
            "test_accuracy": m["accuracy"],
            "test_precision": m["precision"],
            "test_recall": m["recall"],
            "test_f1": m["f1"],
            "test_roc_auc": m["roc_auc"],
        })
        log.info("%-20s CV-AUC=%.3f  test-AUC=%.3f  recall=%.3f  F1=%.3f",
                 name, cv.mean(), m["roc_auc"], m["recall"], m["f1"])

    board = pd.DataFrame(rows).set_index("model").sort_values("test_roc_auc", ascending=False)
    _write_report(board, resolve("reports"))
    return board


def _write_report(board: pd.DataFrame, reports_dir) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 6 — Classical churn classifier leaderboard",
        "",
        "| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in board.iterrows():
        lines.append(
            f"| {name} | {r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_std']:.3f} "
            f"| {r['test_roc_auc']:.3f} | {r['test_accuracy']:.3f} "
            f"| {r['test_precision']:.3f} | {r['test_recall']:.3f} | {r['test_f1']:.3f} |"
        )
    lines += [
        "",
        "**PRD target:** Churn ROC-AUC ≥ 0.80, churn recall ≥ 0.70.",
        "",
        "**Why recall is prioritised.** Churn is the minority class; predicting "
        "'no churn' always gives high accuracy but useless recall. The PRD §3.2 "
        "explicitly de-prioritises accuracy in favour of recall, F1 and ROC-AUC.",
        "",
        "**Why CV-AUC is reported.** 5-fold stratified CV on the training set "
        "shows whether the test-set AUC is a lucky split or a genuine result. "
        "A large gap between CV and test AUC would signal overfitting.",
    ]
    out = reports_dir / "day6_churn_leaderboard.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    board = run()
    print("\nChurn leaderboard (sorted by test ROC-AUC):")
    print(board.round(3).to_string())