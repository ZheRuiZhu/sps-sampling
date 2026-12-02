# -*- coding: utf-8 -*-
"""Minimal runnable example on a synthetic V-shaped solution set.

Run:  python example.py
"""
import numpy as np

from choose_k import choose_k
from sps import select_from_fields

rng = np.random.RandomState(0)
N, H, W = 400, 32, 32

# A synthetic solution set with the paper's V shape: one sign-changing amplitude
# c ~ N(0,1), a fixed smooth mode, and a little noise.
c = rng.normal(0, 1, N)
xx, yy = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
mode = np.sin(np.pi * xx) * np.sin(np.pi * yy)
fields = c[:, None, None] * mode[None] + 0.05 * rng.normal(0, 1, (N, H, W))

k = int(round(0.30 * N))                      # 30% budget, as in the paper
selected, info = select_from_fields(fields, budget=k, K=3)

print("pool          :", N)
print("selected      :", len(selected), "(%.0f%%)" % (100 * len(selected) / N))
print("PCA dims kept :", info["Z"].shape[1])
print("budget / seg  :", info["budget"].tolist())
print("segment sizes :", np.bincount(info["labels"]).tolist())

indices = choose_k(info["Z"], k_range=range(2, 5))
print("\nK by validity index")
for kk, row in indices["table"].items():
    print("  K=%d  silhouette=%.3f  CH=%.1f  DB=%.3f"
          % (kk, row["silhouette"], row["calinski_harabasz"], row["davies_bouldin"]))
print("  -> silhouette K=%d, CH K=%d, DB K=%d"
      % (indices["k_silhouette"], indices["k_calinski_harabasz"], indices["k_davies_bouldin"]))

# NOTE: the validity indices depend on the geometry of the solution set.  This
# synthetic set is a 1-D Gaussian, so the three indices do not all agree on K = 3.
# On the four problems of the paper the silhouette and CH peak, and DB is minimised,
# at K = 3; see Section 5.1 of the paper.
