# -*- coding: utf-8 -*-
"""Segment-count selection for SPS via clustering validity indices.

The paper reads K from the solution set rather than fixing it by hand.  Three
standard indices are computed for each candidate K on the PCA scores:

    silhouette coefficient   -> larger is better
    Calinski-Harabasz index  -> larger is better
    Davies-Bouldin index     -> smaller is better

On the four problems of the paper all three peak/minimise at K = 3.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)


def validity_indices(Z: np.ndarray, K: int, seed: int = 42) -> dict:
    """Silhouette, Calinski-Harabasz and Davies-Bouldin for one K."""
    labels = KMeans(n_clusters=K, random_state=seed, n_init=10).fit_predict(Z)
    return dict(
        silhouette=float(silhouette_score(Z, labels)),
        calinski_harabasz=float(calinski_harabasz_score(Z, labels)),
        davies_bouldin=float(davies_bouldin_score(Z, labels)),
    )


def choose_k(Z: np.ndarray, k_range=range(2, 6), seed: int = 42) -> dict:
    """Evaluate the three indices over ``k_range`` and return the per-K table
    plus the K each index prefers."""
    table = {K: validity_indices(Z, K, seed=seed) for K in k_range}
    return dict(
        table=table,
        k_silhouette=max(table, key=lambda k: table[k]["silhouette"]),
        k_calinski_harabasz=max(table, key=lambda k: table[k]["calinski_harabasz"]),
        k_davies_bouldin=min(table, key=lambda k: table[k]["davies_bouldin"]),
    )
