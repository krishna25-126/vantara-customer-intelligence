"""Day 7 tests: ANN and LSTM shapes + finite metrics."""
import numpy as np
import pytest
import torch

from src.models.churn_ann import ChurnANN, run as run_ann
from src.models.churn_lstm import ChurnLSTM

pytestmark = pytest.mark.slow


def test_ann_output_shape():
    model = ChurnANN(input_dim=10)
    x = torch.randn(4, 10)
    out = model(x)
    assert out.shape == (4,)


def test_lstm_output_shape():
    model = ChurnLSTM()
    x = torch.randn(2, 10, 3)   # (batch, seq_len, channels)
    out = model(x)
    assert out.shape == (2,)


def test_ann_metrics_finite():
    res = run_ann()
    for k in ("roc_auc", "accuracy", "recall"):
        assert np.isfinite(res[k])
    assert 0.0 <= res["roc_auc"] <= 1.0