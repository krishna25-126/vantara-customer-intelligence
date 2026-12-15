"""M9a K-Means segmentation with elbow + silhouette sweep.

Per PRD Section 9:
  * Determine k using the elbow method and silhouette score, not arbitrary k.
  * Output segment assignments + centroids for profiling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils.config import load_config, resolve
from src.utils.logger import get_logger

log = get_logger("segmentation.kmeans")

# RFM + engagement features for clustering (PRD §7 + §9)
SEG_FEATURES = [
    "recency_days", "frequency", "monetary",
    "avg_order_value", "avg_basket_size", "engagement_score",
]
K_RANGE = range(2, 9)


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]

    df = pd.read_parquet(resolve("data/processed/customer_modeling.parquet"))
    X_raw = df[SEG_FEATURES].fillna(0.0).values
    X = StandardScaler().fit_transform(X_raw)

    # --- Elbow + silhouette sweep --------------------------------------
    sweep = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        inertia = km.inertia_
        sweep.append({"k": k, "silhouette": float(sil), "inertia": float(inertia)})
        log.info("k=%d | silhouette=%.3f | inertia=%.0f", k, sil, inertia)

    sweep_df = pd.DataFrame(sweep)
    best_k = int(sweep_df.loc[sweep_df["silhouette"].idxmax(), "k"])
    log.info("best k by silhouette = %d", best_k)

    # --- Final K-Means at best k ---------------------------------------
    km = KMeans(n_clusters=best_k, n_init=10, random_state=seed)
    df["segment_kmeans"] = km.fit_predict(X)
    df["centroid_dist"] = np.linalg.norm(X - km.cluster_centers_[df["segment_kmeans"]], axis=1)

    out = resolve("data/processed/customer_segments.parquet")
    df[["Customer ID", "segment_kmeans", "centroid_dist", *SEG_FEATURES]].to_parquet(out, index=False)
    log.info("saved -> %s  (%d customers, %d clusters)", out, len(df), best_k)

    sweep_df.to_csv(resolve("reports/kmeans_sweep.csv"), index=False)
    return {"best_k": best_k, "sweep": sweep_df}


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    r = run()
    print("\nK-Means sweep:")
    print(r["sweep"].to_string(index=False))
    print("\nBest k:", r["best_k"])