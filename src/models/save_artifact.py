"""M11a Save the production churn model + feature list to models_artifacts/.

The API loads this once at import time and serves predictions without
retraining. Persisting the artifact is the reproducible pattern: a fresh
process gets the exact same model the leaderboard evaluated.
"""
from __future__ import annotations

import joblib
import pandas as pd
from xgboost import XGBClassifier

from src.utils.config import resolve
from src.utils.logger import get_logger

log = get_logger("save_artifact")

NON_FEATURE = ["Customer ID", "churn", "historical_clv"]


def run() -> None:
    proc = resolve("data/processed")
    train = pd.read_parquet(proc / "churn_train.parquet")
    feat_cols = [c for c in train.columns
                 if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(train[c])]

    X_tr = train[feat_cols].fillna(0.0)
    y_tr = train["churn"]

    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr, y_tr)

    artifact_dir = resolve("models_artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_dir / "churn_xgboost.joblib")
    joblib.dump(feat_cols, artifact_dir / "feature_columns.joblib")
    log.info("saved model + feature list to %s", artifact_dir)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    run()