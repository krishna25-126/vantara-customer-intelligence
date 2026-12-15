"""M9b Gaussian Mixture Model segmentation (alternate to K-Means).

Per PRD Section 9: "DBSCAN or Gaussian Mixture Models (one required):
used specifically to test whether K-Means' spherical-cluster assumption is
hiding irregularly shaped or overlapping segments."

Key design: GMM picks its own best k by silhouette (range 2-8), not the
same k as K-Means. This is the real comparison the PRD asks for.
"""
from __future__ import annotations

import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("segmentation.gmm")

SEG_FEATURES = [
    "recency_days", "frequency", "monetary",
    "avg_order_value", "avg_basket_size", "engagement_score",
]


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]

    df = pd.read_parquet(resolve("data/processed/customer_segments.parquet"))
    X = StandardScaler().fit_transform(df[SEG_FEATURES].fillna(0.0).values)

    # --- Sweep k for GMM ---
    sweep = []
    for k in range(2, 9):
        gmm = GaussianMixture(n_components=k, covariance_type="full",
                              n_init=3, random_state=seed)
        labels = gmm.fit_predict(X)
        sil = silhouette_score(X, labels)
        sweep.append({"k": k, "silhouette": float(sil), "bic": float(gmm.bic(X))})
        log.info("GMM k=%d | silhouette=%.3f | BIC=%.0f", k, sil, gmm.bic(X))

    # Pick GMM's own best k by silhouette (higher = better-separated).
    best_k = int(max(sweep, key=lambda r: r["silhouette"])["k"])
    log.info("GMM best k by silhouette = %d (vs K-Means k=%d)",
             best_k, int(df["segment_kmeans"].nunique()))

    # --- Final GMM at its own best k ---
    gmm = GaussianMixture(n_components=best_k, covariance_type="full",
                          n_init=10, random_state=seed)
    gmm.fit(X)
    df["segment_gmm"] = gmm.predict(X)
    df["gmm_max_prob"] = gmm.predict_proba(X).max(axis=1)

    # Preserve all columns (incl. RFM) so profiles.py can read them
    out = resolve("data/processed/customer_segments.parquet")
    df.to_parquet(out, index=False)

    sil_gmm = silhouette_score(X, df["segment_gmm"])
    log.info("GMM final silhouette=%.3f at k=%d", sil_gmm, best_k)
    return {"best_k": best_k, "silhouette": float(sil_gmm), "sweep": sweep}


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    r = run()
    print(f"\nGMM best k = {r['best_k']}  |  silhouette = {r['silhouette']:.3f}")