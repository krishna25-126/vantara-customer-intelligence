"""Day 8 tests: CLV regression metrics and autoencoder anomaly flags."""
import numpy as np
import pandas as pd
import pytest

from src.models.clv_regressor import run as run_clv
from src.models.autoencoder import run as run_ae
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def clv_board():
    return run_clv()


@pytest.fixture(scope="module")
def ae_result():
    return run_ae()


def test_clv_metrics_finite(clv_board):
    for col in ("MAE", "RMSE", "R2"):
        assert np.isfinite(clv_board[col]).all()


def test_clv_three_models(clv_board):
    assert len(clv_board) == 3


def test_ae_anomaly_rate_near_5pct(ae_result):
    # 95th percentile threshold should flag ~5%
    assert 0.02 < ae_result["rate"] / 100 < 0.10


def test_anomaly_file_written(ae_result):
    p = resolve("data/processed/customer_anomalies.parquet")
    assert p.exists()
    df = pd.read_parquet(p)
    assert {"Customer ID", "recon_error", "is_anomaly"} <= set(df.columns)
    assert (df["is_anomaly"] == 1).sum() == ae_result["n_anomalies"]