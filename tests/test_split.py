"""Day 5 tests: split determinism, stratification, and no data leakage."""
import pandas as pd
import pytest

from src.models.data_split import run
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def splits():
    return run()


def test_three_splits_exist(splits):
    assert set(splits.keys()) == {"train", "val", "test"}
    for name, part in splits.items():
        assert len(part) > 100, f"{name} split is empty"


def test_no_customer_overlap_between_splits(splits):
    train_ids = set(splits["train"]["Customer ID"])
    val_ids = set(splits["val"]["Customer ID"])
    test_ids = set(splits["test"]["Customer ID"])
    assert not (train_ids & val_ids), "train/val overlap"
    assert not (train_ids & test_ids), "train/test overlap"
    assert not (val_ids & test_ids), "val/test overlap"


def test_stratification_preserves_churn_rate(splits):
    overall = pd.concat(splits.values())["churn"].mean()
    for name, part in splits.items():
        rate = part["churn"].mean()
        assert abs(rate - overall) < 0.02, f"{name} churn rate {rate:.3f} vs overall {overall:.3f}"


def test_deterministic(splits):
    """Same seed -> identical split sizes on re-run."""
    splits2 = run()
    for name in ("train", "val", "test"):
        assert len(splits[name]) == len(splits2[name])


def test_split_fractions(splits):
    total = sum(len(s) for s in splits.values())
    assert abs(len(splits["train"]) / total - 0.70) < 0.02
    assert abs(len(splits["val"]) / total - 0.15) < 0.02
    assert abs(len(splits["test"]) / total - 0.15) < 0.02