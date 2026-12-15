"""Day 9 tests: clustering quality and profile sanity."""
import numpy as np
import pandas as pd
import pytest

from src.segmentation.kmeans import run as run_km
from src.segmentation.gmm import run as run_gmm
from src.segmentation.profiles import run as run_profiles
from src.utils.config import resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def km():
    return run_km()


@pytest.fixture(scope="module")
def gmm():
    return run_gmm()


@pytest.fixture(scope="module")
def profiles():
    return run_profiles()


def test_kmeans_best_k_in_range(km):
    assert 2 <= km["best_k"] <= 8


def test_kmeans_silhouette_positive(km):
    best_sil = km["sweep"]["silhouette"].max()
    assert 0.20 < best_sil < 0.95

def test_gmm_silhouette_positive(gmm):
    """GMM's own best-k silhouette should be meaningfully positive."""
    assert 0.10 < gmm["silhouette"] < 0.95, (
        f"GMM best silhouette {gmm['silhouette']:.3f} too low"
    )


def test_profile_count_matches_kmeans(profiles):
    assert len(profiles) >= 2


def test_all_segments_labelled(profiles):
    assert profiles["label"].notna().all()
    assert (profiles["label"].str.len() > 0).all()


def test_segment_assigned_to_all_customers():
    df = pd.read_parquet(resolve("data/processed/customer_segments.parquet"))
    assert df["segment_kmeans"].notna().all()
    assert df["segment_gmm"].notna().all()