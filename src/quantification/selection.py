"""Node selection at a matched budget.

The sparsity claim needs a head-to-head at the same number of retained points:
which points should a graph keep? Three strategies are compared under one cap:

* ``uniform`` - evenly spaced detections (the no-method baseline),
* ``degree``  - the detections with the highest natural-visibility degree
  (what an all-point HVG would keep if forced to a budget),
* ``turning`` - the graph's turning points, most prominent first, with the
  endpoints that anchor every visibility graph.

The cap is a maximum per band: a band with fewer points than the budget keeps
all of them, so the same objects participate at every budget.
"""

from __future__ import annotations

import numpy as np

from .multiband import MultiCurve
from .quantify import quantify, visibility_edges

STRATEGIES = ("uniform", "degree", "turning", "hybrid")
HVG_STATS = ("mean", "std", "max", "median", "p90", "skew", "kurt", "leaf_frac")
HVG_BLOCK = len(HVG_STATS)


def _degrees(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    deg = np.zeros(t.size, dtype=float)
    for i, j in visibility_edges(t, y):
        deg[i] += 1.0
        deg[j] += 1.0
    return deg


def uniform_select(t: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    n = t.size
    return np.unique(np.round(np.linspace(0, n - 1, min(k, n))).astype(int))


def degree_select(t: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    deg = _degrees(t, y)
    order = np.argsort(-deg, kind="stable")[: min(k, t.size)]
    return np.sort(order)


def turning_select(t: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Endpoints plus the most prominent extrema, padded uniformly if needed."""
    n = t.size
    k = min(k, n)
    qc = quantify(t, y)
    kinds = np.asarray(qc.kind)
    sig = np.isin(kinds, ("peak", "trough"))
    times = qc.t[sig]
    proms = qc.prominence[sig]
    idx = np.searchsorted(t, times)
    idx = np.clip(idx, 0, n - 1)
    ok = t[idx] == times
    idx, proms = idx[ok], proms[ok]
    order = np.argsort(-proms, kind="stable")

    priority: list[int] = [0, n - 1]
    priority += [int(i) for i in idx[order]]
    priority += [int(i) for i in np.linspace(0, n - 1, min(3, n)).round().astype(int)]
    seen: set[int] = set()
    picked: list[int] = []
    for i in priority:
        if i not in seen:
            seen.add(i)
            picked.append(i)
        if len(picked) == k:
            break
    return np.sort(np.asarray(picked, dtype=int))


def hybrid_select(t: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Half the budget goes to turning points, half to an even fill.

    Turning points capture event shape; the even fill keeps the modulation
    between extrema that an extrema-only sample throws away.
    """
    n = t.size
    k = min(k, n)
    if n <= 3:
        return np.arange(n)
    k_turn = max(2, k // 2)
    seed_idx = turning_select(t, y, min(k_turn, k - 1))
    picked = set(int(i) for i in seed_idx)
    slots = k - len(picked)
    if slots > 0:
        for i in np.linspace(0, n - 1, slots + 2).round().astype(int)[1:-1]:
            if len(picked) >= k:
                break
            picked.add(int(i))
    return np.sort(np.asarray(sorted(picked), dtype=int))


def select(t: np.ndarray, y: np.ndarray, k: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return uniform_select(t, y, k)
    if strategy == "degree":
        return degree_select(t, y, k)
    if strategy == "turning":
        return turning_select(t, y, k)
    if strategy == "hybrid":
        return hybrid_select(t, y, k)
    raise ValueError(f"unknown strategy {strategy!r}")


def resample_curves(
    curves: list[MultiCurve], budget: int, strategy: str
) -> list[MultiCurve]:
    """Re-point every band at the same budget cap with one strategy."""
    out: list[MultiCurve] = []
    for c in curves:
        bands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for b, (t, y) in c.bands.items():
            keep_t = np.concatenate([[True], np.diff(t) > 0])
            t, y = t[keep_t], y[keep_t]
            keep = select(t, y, budget, strategy)
            if keep.size >= 3:
                bands[b] = (t[keep], y[keep])
        if bands:
            out.append(MultiCurve(c.object_id, c.label, bands))
    return out


def hvg_descriptors(t: np.ndarray, y: np.ndarray) -> list[float]:
    """All-point HVG degree statistics, the descriptors of the prior art."""
    deg = _degrees(t, y)
    std = float(deg.std())
    z = (deg - deg.mean()) / std if std > 1e-12 else np.zeros_like(deg)
    return [
        float(deg.mean()),
        std,
        float(deg.max()),
        float(np.median(deg)),
        float(np.percentile(deg, 90)),
        float(np.mean(z**3)),
        float(np.mean(z**4) - 3.0),
        float(np.mean(deg == 1)),
    ]


def hvg_feature_matrix(curves: list[MultiCurve]) -> np.ndarray:
    x = np.full((len(curves), len(("u", "g", "r", "i", "z", "Y")) * HVG_BLOCK), np.nan)
    for i, c in enumerate(curves):
        for b, (t, y) in c.bands.items():
            x[i, b * HVG_BLOCK : (b + 1) * HVG_BLOCK] = hvg_descriptors(t, y)
    return x
