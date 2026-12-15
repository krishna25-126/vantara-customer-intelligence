"""M7b Sequence LSTM for churn from per-customer purchase histories.

PRD Section 8.2: "LSTM: trained on time-ordered sequences of each customer's
purchase events (amount, gap-in-days, category) to model sequential purchase
behavior and improve next-purchase-timing prediction beyond what static
features capture."
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("churn_lstm")

SEQ_LEN = 10          # last 10 invoices per customer
N_CHANNELS = 3        # (amount, gap_days, is_return)


class ChurnLSTM(nn.Module):
    def __init__(self, input_size: int = N_CHANNELS, hidden_size: int = 32, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def build_sequences(tx: pd.DataFrame, cutoff: pd.Timestamp,
                    customer_ids: list) -> tuple[np.ndarray, np.ndarray]:
    """For each customer, take the last SEQ_LEN invoices before cutoff.
    Each invoice is summarized as [total_amount, gap_days_since_prev, any_return].
    """
    tx = tx[tx["has_customer_id"]].copy()
    tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])
    tx = tx[tx["InvoiceDate"] < cutoff]
    tx["line_spend"] = tx["Quantity"] * tx["Price"]

    # Invoice-level summary
    inv = (
        tx.groupby(["Customer ID", "Invoice"])
        .agg(amount=("line_spend", "sum"),
             invoice_date=("InvoiceDate", "min"),
             has_return=("is_return", "max"))
        .reset_index()
        .sort_values(["Customer ID", "invoice_date"])
    )

    seqs, mask = [], []
    for cid in customer_ids:
        g = inv[inv["Customer ID"] == cid].tail(SEQ_LEN)
        if len(g) == 0:
            seqs.append(np.zeros((SEQ_LEN, N_CHANNELS), dtype=np.float32))
            mask.append(0)
            continue
        amounts = g["amount"].values.astype(np.float32)
        dates = g["invoice_date"].values
        gaps = np.diff(np.concatenate([[dates[0]], dates])).astype("timedelta64[D]").astype(np.float32)
        gaps[0] = 0.0
        ret = g["has_return"].values.astype(np.float32)
        arr = np.stack([amounts, gaps, ret], axis=1)
        # Pad to SEQ_LEN (pad on the left, chronological)
        if arr.shape[0] < SEQ_LEN:
            pad = np.zeros((SEQ_LEN - arr.shape[0], N_CHANNELS), dtype=np.float32)
            arr = np.vstack([pad, arr])
        seqs.append(arr)
        mask.append(1)
    return np.stack(seqs), np.array(mask, dtype=np.float32)


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    tx = pd.read_parquet(resolve("data/interim/transactions_clean.parquet"))
    proc = resolve(cfg["paths"]["processed_dir"])
    train = pd.read_parquet(proc / "churn_train.parquet")
    val = pd.read_parquet(proc / "churn_val.parquet")
    test = pd.read_parquet(proc / "churn_test.parquet")
    cutoff = pd.Timestamp("2011-09-09")

    X_tr, _ = build_sequences(tx, cutoff, train["Customer ID"].tolist())
    X_va, _ = build_sequences(tx, cutoff, val["Customer ID"].tolist())
    X_te, _ = build_sequences(tx, cutoff, test["Customer ID"].tolist())
    y_tr = train["churn"].values.astype(np.float32)
    y_va = val["churn"].values.astype(np.float32)
    y_te = test["churn"].values.astype(np.float32)

    # Standardize channels across train sequence (channel-wise)
    mean = X_tr.reshape(-1, N_CHANNELS).mean(axis=0)
    std = X_tr.reshape(-1, N_CHANNELS).std(axis=0) + 1e-6
    for arr in (X_tr, X_va, X_te):
        arr -= mean
        arr /= std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChurnLSTM().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos = y_tr.sum()
    neg = len(y_tr) - pos
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                    batch_size=128, shuffle=True, drop_last=True)
    va_x = torch.from_numpy(X_va).to(device)
    va_y = torch.from_numpy(y_va).to(device)

    best_val, best_state, wait = float("inf"), None, 0
    for epoch in range(1, 31):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(model(va_x), va_y).item()
        if va_loss < best_val:
            best_val, best_state, wait = va_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 5:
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
    log.info("LSTM test: AUC=%.3f accuracy=%.3f recall=%.3f", auc, acc, rec)
    _write_report({"roc_auc": auc, "accuracy": acc, "recall": rec},
                  resolve("reports"), "day7_lstm_report.md")
    return {"roc_auc": auc, "accuracy": acc, "recall": rec}


def _write_report(metrics: dict, reports_dir, fname: str):
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 7 — Sequence LSTM churn classifier",
        "",
        f"- **Test ROC-AUC:** {metrics['roc_auc']:.3f}",
        f"- **Test accuracy:** {metrics['accuracy']:.3f}",
        f"- **Test recall (churned):** {metrics['recall']:.3f}",
        "",
        "**Input:** last 10 invoices per customer summarized as `[amount, gap_days, is_return]`. "
        "Sequences are padded on the left (chronological order preserved).",
    ]
    out = reports_dir / fname
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    run()