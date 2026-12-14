"""Multi-scale persistence graph for light curves.

A single-scale turning-point graph cannot say whether an extremum is noise that
vanishes at the next smoothing level or a real feature that survives five. This
representation builds the graph across scales:

* nodes  - turning points detected at each smoothing scale (0, 1, 2, 4, 8, 16 d),
* edges  - natural visibility within a scale, plus a persistence edge linking
  each event to the same event at the next scale,
* node attributes - time, normalized flux, kind, prominence, width, scale, and
  persistence (how many further scales the event survives).

The result is a layered graph a message-passing network can walk both in time
and in scale, and its summary features describe the *stability* of structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .quantify import estimate_noise, normalize_flux, visibility_edges

SCALES_DAYS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
KIND_PEAK = 0
KIND_TROUGH = 1


@dataclass
class ScaleGraph:
    t: np.ndarray
    y: np.ndarray
    node_t: np.ndarray
    node_y: np.ndarray
    node_kind: np.ndarray
    node_scale: np.ndarray
    node_prom: np.ndarray
    node_width: np.ndarray
    node_persistence: np.ndarray
    edges: list[tuple[int, int, int]] = field(default_factory=list)  # (i, j, type)
    smoothed: list[np.ndarray] = field(default_factory=list)

    @property
    def n_nodes(self) -> int:
        return int(self.node_t.size)

    def visibility_edges(self) -> list[tuple[int, int, int]]:
        return [e for e in self.edges if e[2] == 0]

    def persistence_edges(self) -> list[tuple[int, int, int]]:
        return [e for e in self.edges if e[2] == 1]


def _extrema_at_scale(
    t: np.ndarray, ys: np.ndarray, thr: float
) -> tuple[list[float], list[float], list[int], list[float], list[float]]:
    peaks, pprop = find_peaks(ys, prominence=thr, width=1)
    troughs, tprop = find_peaks(-ys, prominence=thr, width=1)
    out = []
    for idx, kind, props in ((peaks, KIND_PEAK, pprop), (troughs, KIND_TROUGH, tprop)):
        for k, i in enumerate(idx):
            out.append(
                (
                    float(t[i]),
                    float(ys[i]),
                    int(kind),
                    float(props["prominences"][k]),
                    float(props["widths"][k]),
                )
            )
    out.sort(key=lambda r: r[0])
    return ([r[0] for r in out], [r[1] for r in out], [r[2] for r in out],
            [r[3] for r in out], [r[4] for r in out])


def build_scale_graph(
    t: np.ndarray,
    y: np.ndarray,
    scales: tuple[float, ...] = SCALES_DAYS,
    min_prominence: float = 0.03,
) -> ScaleGraph:
    """Build the multi-scale persistence graph for one light curve."""
    t = np.asarray(t, dtype=float)
    order = np.argsort(t)
    t, y = t[order], np.asarray(y, dtype=float)[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, y = t[keep], y[keep]
    yn, _ = normalize_flux(y)
    med_dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0

    node_t, node_y, node_kind, node_scale, node_prom, node_width = [], [], [], [], [], []
    scale_slices: list[slice] = []
    smoothed: list[np.ndarray] = []
    for si, scale in enumerate(scales):
        # scale is a smoothing FWHM in days; convert to a Gaussian sigma in samples
        sigma = scale / (2.355 * med_dt) if scale > 0 else 0.0
        ys = gaussian_filter1d(yn, sigma) if sigma > 0 else yn
        smoothed.append(ys)
        noise = estimate_noise(ys)
        thr = max(2.5 * noise, min_prominence)
        et, ey, ek, ep, ew = _extrema_at_scale(t, ys, thr)
        start = len(node_t)
        node_t.extend(et)
        node_y.extend(ey)
        node_kind.extend(ek)
        node_scale.extend([si] * len(et))
        node_prom.extend(ep)
        node_width.extend([w * med_dt for w in ew])
        scale_slices.append(slice(start, len(node_t)))

    node_t = np.asarray(node_t, dtype=float)
    node_y = np.asarray(node_y, dtype=float)
    node_kind = np.asarray(node_kind, dtype=int)
    node_scale = np.asarray(node_scale, dtype=int)
    node_prom = np.asarray(node_prom, dtype=float)
    node_width = np.asarray(node_width, dtype=float)
    node_persistence = np.zeros(node_t.size, dtype=float)

    edges: list[tuple[int, int, int]] = []

    # visibility within each scale
    for si, sl in enumerate(scale_slices):
        idx = np.arange(sl.start, sl.stop)
        if idx.size < 2:
            continue
        xs, ys = node_t[idx], node_y[idx]
        for i, j in visibility_edges(xs, ys):
            edges.append((int(idx[i]), int(idx[j]), 0))

    # persistence: link each event to the same kind at the next scale, nearest in
    # time, within a tolerance that grows with the scale separation
    next_map: dict[int, int] = {}
    for si in range(len(scales) - 1):
        a, b = scale_slices[si], scale_slices[si + 1]
        ia = np.arange(a.start, a.stop)
        ib = np.arange(b.start, b.stop)
        if ia.size == 0 or ib.size == 0:
            continue
        tol = max(2.5 * med_dt, 0.35 * scales[si + 1])
        for u in ia:
            same = ib[node_kind[ib] == node_kind[u]]
            if same.size == 0:
                continue
            dv = np.abs(node_t[same] - node_t[u])
            k = int(np.argmin(dv))
            if dv[k] <= tol:
                v = int(same[k])
                edges.append((int(u), v, 1))
                next_map[int(u)] = v

    # survival = how many further scales this event's chain reaches
    for u in range(node_t.size):
        steps, cur, seen = 0, u, set()
        while cur in next_map and cur not in seen:
            seen.add(cur)
            cur = next_map[cur]
            steps += 1
        node_persistence[u] = float(steps)

    return ScaleGraph(
        t=t, y=yn, node_t=node_t, node_y=node_y, node_kind=node_kind,
        node_scale=node_scale, node_prom=node_prom, node_width=node_width,
        node_persistence=node_persistence, edges=edges, smoothed=smoothed,
    )


def scale_features(t: np.ndarray, y: np.ndarray, scales: tuple[float, ...] = SCALES_DAYS) -> list[float]:
    """Summary features of the multi-scale graph (fixed length)."""
    g = build_scale_graph(t, y, scales)
    span = float(t.max() - t.min()) + 1e-9
    feats: list[float] = []
    for si in range(len(scales)):
        m = g.node_scale == si
        n = int(m.sum())
        feats.append(n / (span / 10.0))  # events per 10 days
        feats.append(float(np.mean(g.node_prom[m])) if n else 0.0)
        feats.append(float(np.mean(g.node_width[m])) / span if n else 0.0)
    n_nodes = max(g.n_nodes, 1)
    feats.append(float(g.node_persistence.mean()) if g.n_nodes else 0.0)
    feats.append(float(g.node_persistence.max()) if g.n_nodes else 0.0)
    feats.append(float(np.mean(g.node_persistence >= 2)) if g.n_nodes else 0.0)
    feats.append(len(g.persistence_edges()) / n_nodes)
    feats.append(len(g.visibility_edges()) / n_nodes)
    return feats


def scale_feature_names(scales: tuple[float, ...] = SCALES_DAYS) -> list[str]:
    names: list[str] = []
    for s in scales:
        tag = f"{s:g}d"
        names += [f"rate_{tag}", f"prom_{tag}", f"width_{tag}"]
    return names + ["persistence_mean", "persistence_max", "persist_ge2_frac",
                    "persist_edges_per_node", "vis_edges_per_node"]
