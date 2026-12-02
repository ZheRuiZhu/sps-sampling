# -*- coding: utf-8 -*-
"""Span-Proportional Sampling (SPS).

SPS selects a training subset from a labelled pool of solution fields, without a
surrogate and without per-sample scoring.  Three stages:

1. reduce the solution fields by PCA, keeping a cumulative variance fraction `tau`;
2. partition the scores into `K` segments with K-means;
3. allocate the budget to each segment in proportion to its mean radius in the
   reduced space, and cover each segment with farthest-point sampling.

Only the solution fields (the outputs) are read.  The method is designed for the
"select a subset from an already labelled pool" setting; it does not apply to online
acquisition, where the labels are produced while selecting.

Reference:
    Zherui Zhu, Xufeng Xiao, Hui Xu.
    Span-Proportional Sampling for Fourier Neural Operator Training on Steady
    Convection-Dominated Diffusion and Poisson Problems.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def farthest_point_sampling(Z: np.ndarray, k: int,
                            pre_selected: np.ndarray | None = None) -> np.ndarray:
    """Deterministic farthest-point sampling in the rows of ``Z``.

    The first point is the one farthest from the origin, or, when
    ``pre_selected`` is given, the one farthest from those points.  Passing the
    points already chosen by earlier segments is what spreads the selection
    across segments instead of restarting inside each one.
    """
    n = len(Z)
    if k <= 0:
        return np.array([], dtype=int)
    if k >= n:
        return np.arange(n)
    if pre_selected is not None and len(pre_selected) > 0:
        d_min = np.linalg.norm(Z[:, None, :] - pre_selected[None, :, :], axis=2).min(axis=1)
    else:
        d_min = np.linalg.norm(Z, axis=1)
    chosen = []
    for _ in range(k):
        nxt = int(np.argmax(d_min))
        chosen.append(nxt)
        d_min = np.minimum(d_min, np.linalg.norm(Z - Z[nxt], axis=1))
        d_min[chosen] = -np.inf
    return np.array(chosen, dtype=int)


def assign_budget(Z: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Radius-proportional budget: R_r = mean ||z - centroid_r|| per segment."""
    K = int(labels.max()) + 1
    R = np.array([np.linalg.norm(Z[labels == c] - Z[labels == c].mean(axis=0), axis=1).mean()
                  for c in range(K)])
    share = R / R.sum()
    B = np.floor(share * k).astype(int)
    B[int(np.argmax(share))] += k - B.sum()          # the remainder goes to the widest segment
    return B, R


def sps_select(Z: np.ndarray, k: int, K: int = 3, seed: int = 42) -> np.ndarray:
    """Select ``k`` rows of the PCA scores ``Z`` (already reduced)."""
    labels = KMeans(n_clusters=K, random_state=seed, n_init=10).fit_predict(Z)
    B, _ = assign_budget(Z, labels, k)
    selected: list[int] = []
    for c in range(K):
        idx = np.where(labels == c)[0]
        if B[c] <= 0:
            continue
        pre = Z[selected] if selected else None
        take = farthest_point_sampling(Z[idx], min(B[c], len(idx)), pre)
        selected.extend(idx[take].tolist())
    return np.array(sorted(set(selected))[:k])


def select_from_fields(fields: np.ndarray, budget: int, K: int = 3,
                       tau: float = 0.95, seed: int = 42) -> tuple[np.ndarray, dict]:
    """End-to-end SPS on raw solution fields.

    Parameters
    ----------
    fields : array of shape (N, ...)
        Solution fields of the labelled pool; all dimensions after the first are
        flattened before PCA.
    budget : int
        Number of samples to select.
    K : int
        Number of segments (the paper fixes K = 3 from the V-shape geometry; see
        ``choose_k.py`` for the validity-index check).
    tau : float
        Cumulative variance fraction retained by PCA.

    Returns
    -------
    selected : int array
        Indices into ``fields``.
    info : dict
        ``Z`` (PCA scores), ``labels`` (segment per pool sample), ``budget``
        (per-segment budget), ``explained_variance``.
    """
    flat = fields.reshape(len(fields), -1)
    pca = PCA(n_components=tau, random_state=seed)
    Z = pca.fit_transform(flat)
    selected = sps_select(Z, budget, K=K, seed=seed)
    labels = KMeans(n_clusters=K, random_state=seed, n_init=10).fit_predict(Z)
    B, _ = assign_budget(Z, labels, budget)
    info = dict(Z=Z, labels=labels, budget=B,
                explained_variance=pca.explained_variance_ratio_)
    return selected, info
