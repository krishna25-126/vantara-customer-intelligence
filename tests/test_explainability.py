"""Day 10 tests: SHAP, LIME, PDP outputs exist and are sane."""
import numpy as np
import pytest

from src.explainability.shap_wrapper import run as run_shap
from src.explainability.lime_wrapper import run as run_lime
from src.explainability.pdp import run as run_pdp
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def shap_result():
    return run_shap()


@pytest.fixture(scope="module")
def lime_result():
    return run_lime()


def test_shap_returns_importance(shap_result):
    assert len(shap_result["importance"]) > 3
    assert shap_result["importance"].iloc[0] > 0


def test_shap_three_examples(shap_result):
    labels = {e["label"] for e in shap_result["examples"]}
    assert labels == {"low-risk", "high-risk", "borderline"}


def test_shap_plain_language_non_empty(shap_result):
    for e in shap_result["examples"]:
        assert e["explanation"].startswith("Flagged because:")


def test_lime_returns_explanations(lime_result):
    assert len(lime_result["lime_list"]) > 0
    assert 0.0 <= lime_result["prob"] <= 1.0


def test_pdp_creates_figure():
    run_pdp()
    p = resolve("reports/figures/day10_pdp.png")
    assert p.exists() and p.stat().st_size > 2000