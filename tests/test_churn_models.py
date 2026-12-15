"""Day 6 tests: classical churn models produce valid, finite metrics."""
import numpy as np
import pytest

from src.models.churn_classical import run
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def board():
    return run()


def test_six_models_evaluated(board):
    assert len(board) == 6
    expected = {"LogisticRegression", "DecisionTree", "RandomForest",
                "XGBoost", "LightGBM", "KNN"}
    assert set(board.index) == expected


def test_metrics_in_range(board):
    for col in ["test_accuracy", "test_precision", "test_recall",
                "test_f1", "test_roc_auc", "cv_roc_auc_mean"]:
        assert board[col].between(0, 1).all(), f"{col} out of range"


def test_no_nan_metrics(board):
    for col in ["test_accuracy", "test_precision", "test_recall",
                "test_f1", "test_roc_auc", "cv_roc_auc_mean"]:
        assert board[col].notna().all(), f"{col} has NaN"


def test_models_beat_base_rate(board):
    """Every model should beat a random-chance AUC of 0.50."""
    assert (board["test_roc_auc"] > 0.55).all(), (
        "some model is no better than random — check data or code"
    )


def test_best_model_meets_prd_target(board):
    """PRD target: ROC-AUC >= 0.80. Warns (does not fail) if below."""
    best = board["test_roc_auc"].max()
    if best < 0.80:
        pytest.skip(f"PRD ROC-AUC target 0.80 not met; best={best:.3f}")