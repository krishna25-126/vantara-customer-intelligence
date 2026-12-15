"""M5a Stratified train/val/test split (70/15/15) with a fixed random seed.

Per PRD Section 8.3: "All models must be trained with a fixed random seed
and a stratified train/validation/test split (recommended 70/15/15) to keep
comparisons fair."
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("data_split")

# Columns that are NOT features (identifier + target)
NON_FEATURE = ["Customer ID", "churn"]
CAT_FEATURES = ["Country"]


def load_modeling_table() -> pd.DataFrame:
    return pd.read_parquet(resolve("data/processed/customer_modeling.parquet"))


def split_and_save(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Stratified 70 / 15 / 15 split on `churn`."""
    seed = cfg["project"]["seed"]
    frac_tr = cfg["modeling"]["train_split"]
    frac_va = cfg["modeling"]["val_split"]

    # First split off test (15%), then split remaining into train (70) / val (15)
    test_frac = 1.0 - frac_tr - frac_va
    train_val, test = train_test_split(
        df, test_size=test_frac, random_state=seed, stratify=df["churn"]
    )
    val_frac_of_tv = frac_va / (frac_tr + frac_va)
    train, val = train_test_split(
        train_val, test_size=val_frac_of_tv, random_state=seed, stratify=train_val["churn"]
    )

    log.info("split sizes -> train=%d  val=%d  test=%d", len(train), len(val), len(test))
    log.info("churn rates -> train=%.2f%%  val=%.2f%%  test=%.2f%%",
             train["churn"].mean() * 100, val["churn"].mean() * 100, test["churn"].mean() * 100)

    out_dir = resolve(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(out_dir / f"churn_{name}.parquet", index=False)
        log.info("  saved %s", out_dir / f"churn_{name}.parquet")

    return {"train": train, "val": val, "test": test}


def run(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    df = load_modeling_table()
    return split_and_save(df, cfg)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    run()