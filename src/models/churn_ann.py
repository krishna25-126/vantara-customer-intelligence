"""M7a Feed-forward ANN for churn classification (PyTorch).

PRD Section 8.2: "a feed-forward network on the same engineered feature set
as the classical models, used as a direct accuracy/AUC comparison point.
Must include batch normalization, dropout, and early stopping on validation loss."
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("churn_ann")

NON_FEATURE = ["Customer ID", "churn"]


class ChurnANN(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_splits(cfg):
    proc = resolve(cfg["paths"]["processed_dir"])
    return (
        pd.read_parquet(proc / "churn_train.parquet"),
        pd.read_parquet(proc / "churn_val.parquet"),
        pd.read_parquet(proc / "churn_test.parquet"),
    )


def get_features(df):
    cols = [c for c in df.columns if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(df[c])]
    return cols


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    train, val, test = load_splits(cfg)
    feat_cols = get_features(train)

    scaler = StandardScaler().fit(train[feat_cols].fillna(0.0))
    X_tr = scaler.transform(train[feat_cols].fillna(0.0)).astype(np.float32)
    X_va = scaler.transform(val[feat_cols].fillna(0.0)).astype(np.float32)
    X_te = scaler.transform(test[feat_cols].fillna(0.0)).astype(np.float32)
    y_tr = train["churn"].values.astype(np.float32)
    y_va = val["churn"].values.astype(np.float32)
    y_te = test["churn"].values.astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChurnANN(len(feat_cols)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Class weighting (balanced)
    pos = y_tr.sum()
    neg = len(y_tr) - pos
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                    batch_size=128, shuffle=True, drop_last=True)
    va_x = torch.from_numpy(X_va).to(device)
    va_y = torch.from_numpy(y_va).to(device)

    best_val, best_state, wait = float("inf"), None, 0
    history = []
    for epoch in range(1, 51):
        model.train()
        total, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
            n += xb.size(0)
        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(model(va_x), va_y).item()
        history.append((total / max(1, n), va_loss))
        if va_loss < best_val:
            best_val, best_state, wait = va_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 7:
                log.info("early stop at epoch %d (best val loss %.4f)", epoch, best_val)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits = model(torch.from_numpy(X_te).to(device)).cpu().numpy()
    te_proba = 1.0 / (1.0 + np.exp(-te_logits))
    te_pred = (te_proba > 0.5).astype(int)

    auc = roc_auc_score(y_te, te_proba)
    acc = float((te_pred == y_te).mean())
    rec = float(((te_pred == 1) & (y_te == 1)).sum() / max(1, (y_te == 1).sum()))

    log.info("ANN test: AUC=%.3f accuracy=%.3f recall=%.3f", auc, acc, rec)
    _write_report({"roc_auc": auc, "accuracy": acc, "recall": rec},
                  history, resolve("reports"), "day7_ann_report.md")
    return {"roc_auc": auc, "accuracy": acc, "recall": rec, "history": history}


def _write_report(metrics: dict, history, reports_dir, fname: str):
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 7 — Feed-forward ANN churn classifier",
        "",
        f"- **Test ROC-AUC:** {metrics['roc_auc']:.3f}",
        f"- **Test accuracy:** {metrics['accuracy']:.3f}",
        f"- **Test recall (churned):** {metrics['recall']:.3f}",
        "",
        "## Training trajectory",
        "",
        f"- Initial train loss: {history[0][0]:.4f}",
        f"- Final train loss: {history[-1][0]:.4f}",
        f"- Best val loss: {min(h[1] for h in history):.4f}",
    ]
    out = reports_dir / fname
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    run()