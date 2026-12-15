"""M8a Customer Lifetime Value regression (PRD Section 8.1, 3.2).

PRD target: CLV R^2 >= 0.60 on test set. Metrics reported: MAE, RMSE, R^2.
Features: numeric customer features (excluding the historical_clv feature
itself — that would be circular; we predict a forward CLV proxy from the
behavioural features).

Target definition: forward CLV proxy = spend in the 90 days after cutoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("clv_regressor")

NON_FEATURE = ["Customer ID", "churn", "historical_clv", "future_clv"]


def build_clv_target(tx: pd.DataFrame, cutoff: pd.Timestamp, horizon_days: int = 90) -> pd.DataFrame:
    """Forward CLV = total net spend in [cutoff, cutoff+horizon)."""
    tx = tx[tx["has_customer_id"]].copy()
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])
    tx["line_spend"] = tx["Quantity"] * tx["Price"]
    end = cutoff + pd.Timedelta(days=horizon_days)
    window = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < end)]
    return window.groupby("Customer ID")["line_spend"].sum().clip(lower=0).rename("future_clv").reset_index()


def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]

    tx = pd.read_parquet(resolve("data/interim/transactions_clean.parquet"))
    cutoff = pd.Timestamp("2011-09-09")
    target = build_clv_target(tx, cutoff)

    proc = resolve(cfg["paths"]["processed_dir"])
    train = pd.read_parquet(proc / "churn_train.parquet")
    val = pd.read_parquet(proc / "churn_val.parquet")
    test = pd.read_parquet(proc / "churn_test.parquet")

    for name, part in [("train", train), ("val", val), ("test", test)]:
        merged = part.merge(target, on="Customer ID", how="left")
        merged["future_clv"] = merged["future_clv"].fillna(0.0)

        feat_cols = [c for c in merged.columns
                     if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(merged[c])]
        X, y = merged[feat_cols].fillna(0.0), merged["future_clv"]

        if name == "train":
            train_X, train_y, feat_cols_final = X, y, feat_cols
        elif name == "val":
            val_X, val_y = X, y
        else:
            test_X, test_y = X, y

    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9,
                                 random_state=seed, n_jobs=-1, verbosity=0),
    }

    rows = []
    for name, model in models.items():
        model.fit(train_X, train_y)
        preds = model.predict(test_X)
        rows.append({
            "model": name,
            "MAE": float(mean_absolute_error(test_y, preds)),
            "RMSE": float(root_mean_squared_error(test_y, preds)),
            "R2": float(r2_score(test_y, preds)),
        })
        log.info("%-14s MAE=%.2f RMSE=%.2f R2=%.3f",
                 name, rows[-1]["MAE"], rows[-1]["RMSE"], rows[-1]["R2"])

    board = pd.DataFrame(rows).set_index("model").sort_values("R2", ascending=False)
    _write_report(board, resolve("reports"), cfg["modeling"]["clv_target_r2"])
    return board


def _write_report(board: pd.DataFrame, reports_dir, target_r2: float) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    best_r2 = board["R2"].max()
    lines = [
        "# Day 8 — CLV regression leaderboard",
        "",
        "| Model | MAE | RMSE | R² |",
        "|---|---|---|---|",
    ]
    for name, r in board.iterrows():
        lines.append(f"| {name} | {r['MAE']:.2f} | {r['RMSE']:.2f} | {r['R2']:.3f} |")
    lines += [
        "",
        f"**PRD target:** CLV R² ≥ {target_r2:.2f}. "
        f"Best model: **{board.index[0]}** at R² = **{best_r2:.3f}** — "
        f"{'MET' if best_r2 >= target_r2 else 'MISSED'}.",
        "",
        "**Target definition.** Forward CLV = total net spend in the 90 days "
        "after the cutoff (the same post-cutoff window used for the churn label). "
        "The historical_clv feature is excluded from the predictors so the model "
        "predicts forward value from behaviour, not from past spend trivially.",
    ]
    out = reports_dir / "day8_clv_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    board = run()
    print("\nCLV leaderboard:")
    print(board.round(3).to_string())