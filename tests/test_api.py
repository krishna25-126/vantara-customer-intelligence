"""Day 11 tests: FastAPI endpoints work via TestClient."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.utils.config import resolve

pytestmark = pytest.mark.slow

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def ensure_artifact():
    """Build the artifact once before running the tests."""
    from src.models.save_artifact import run
    run()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["n_features"] > 5
    assert "churn" == body["target"]


def test_predict():
    sample = {
        "recency_days": 200.0, "frequency": 2.0, "monetary": 100.0,
        "avg_order_value": 50.0, "avg_basket_size": 5.0, "total_units": 10.0,
        "return_rate": 0.0, "engagement_score": 0.2,
        "frequency_trend": -0.1, "interpurchase_variance": 30.0,
        "discount_ratio": 0.1, "seasonal_concentration": 0.6,
    }
    r = client.post("/predict", json=sample)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert body["explanation"].startswith("Flagged because:")

def test_predict_invalid_input():
    r = client.post("/predict", json={"recency_days": -10})
    assert r.status_code == 422   # Pydantic validation error


def test_predict_batch(tmp_path):
    df = pd.read_parquet(resolve("data/processed/churn_test.parquet")).head(5)
    csv = tmp_path / "batch.csv"
    df.to_csv(csv, index=False)
    with open(csv, "rb") as f:
        r = client.post("/predict/batch", files={"file": ("batch.csv", f, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["n_rows"] == 5
    assert len(body["churn_probabilities"]) == 5