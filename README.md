# Span-Proportional Sampling (SPS)

Reference implementation of **Span-Proportional Sampling**, a training-subset selection
rule for neural operators (FNO) trained on a labelled pool of solved PDE instances.

SPS decides **how many samples each part of the solution set should receive** by the
geometry of the solution set itself. It needs one pass over the pool, no surrogate, and
no per-sample scoring.

## Method

1. **Reduce** the solution fields by PCA, keeping the components that explain a
   cumulative variance fraction `tau` (default 0.95).
2. **Partition** the scores into `K` segments by K-means (the paper reads `K = 3` from
   the V-shape geometry; `choose_k.py` checks it with clustering validity indices).
3. **Allocate** the budget to each segment in proportion to its mean radius in the
   reduced space, `B_r = k · R_r / Σ_j R_j`.
4. **Cover** each segment with farthest-point sampling, sharing the points already
   selected so that the selection spreads across segments.

The rule is single-pass and linear in the pool size.

## Install

```bash
pip install -r requirements.txt
```

## Quick start

```python
import numpy as np
from sps import select_from_fields

fields = np.load("solution_fields.npy")        # (N, H, W) or any (N, ...) shape
selected, info = select_from_fields(fields, budget=int(0.3 * len(fields)), K=3)
print(selected, info["budget"])
```

`info` returns the PCA scores (`Z`), the segment label of every pool sample
(`labels`), the per-segment budget (`budget`) and the explained-variance ratio.

### Choosing K

```python
from choose_k import choose_k
res = choose_k(info["Z"], k_range=range(2, 5))
print(res["k_silhouette"], res["k_calinski_harabasz"], res["k_davies_bouldin"])
```

The validity indices depend on the geometry of the solution set. On the four problems
of the paper the silhouette and Calinski-Harabasz indices peak, and Davies-Bouldin is
minimised, at **K = 3**. The synthetic set in `example.py` is a 1-D Gaussian and does
not reproduce that consensus; it only demonstrates the API.

### Full example

```bash
python example.py
```

## API

| function                                                         | purpose                                 |
| ---------------------------------------------------------------- | --------------------------------------- |
| `sps.select_from_fields(fields, budget, K=3, tau=0.95, seed=42)` | end-to-end selection from raw fields    |
| `sps.sps_select(Z, k, K=3, seed=42)`                             | selection on already-reduced PCA scores |
| `sps.assign_budget(Z, labels, k)`                                | radius-proportional budget              |
| `sps.farthest_point_sampling(Z, k, pre_selected=None)`           | farthest-point cover                    |
| `choose_k.choose_k(Z, k_range, seed=42)`                         | validity indices and the K they prefer  |

## Notes

- The input is the **labelled** pool of solution fields. SPS reads the outputs, so it
  applies to subset selection from a solved pool, not to online acquisition.
- `tau = 0.95` and `K = 3` are the values used in the paper.
- All randomness is seeded (`seed=42`); the selection is deterministic given the pool.
- **Farthest-point start.** The traversal starts at the point farthest from the origin,
  or, when a segment is not the first, from the points already selected. This is the
  implementation used in the paper.
- **Budget truncation.** If a segment's budget exceeds its size, the selection is capped
  at the segment size, so the returned set can be smaller than the requested budget. In
  the paper's settings (819-sample pool, budgets up to 40%) this does not occur.

## Training code and data

The network and the training loop are built on the official
[neuraloperator](https://github.com/neuraloperator/neuraloperator) library; they are not
duplicated here, because they are a standard FNO recipe. The datasets used in the paper
are available from the corresponding author on reasonable request.

## Citation

If you use this code, please cite:

> Zherui Zhu, Xufeng Xiao, Hui Xu. Span-Proportional Sampling for Fourier Neural
> Operator Training on Steady Convection-Dominated Diffusion and Poisson Problems.

