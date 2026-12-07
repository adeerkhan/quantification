"""Turn a light curve into a sparse, timestamped visibility graph.

The pipeline mirrors the LYNX-ECG construction, translated to light curves:

1. normalize the flux robustly (median / 5-95% range),
2. detect turning points (noise-aware prominence),
3. insert support nodes across long gaps,
4. connect nodes by natural visibility, directed forward in time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass
class QuantifiedCurve:
    t: np.ndarray            # node times
    y: np.ndarray            # normalized node flux
    kind: list[str]          # "peak" | "trough" | "endpoint" | "support"
    prominence: np.ndarray
    width: np.ndarray        # in time units
    edges: list[tuple[int, int]]
    sample_t: np.ndarray
    sample_y: np.ndarray
    scale: float
    noise: float

    @property
    def n_nodes(self) -> int:
        return int(self.t.size)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def signal_mask(self) -> np.ndarray:
        return np.isin(np.asarray(self.kind), ("peak", "trough"))


def normalize_flux(y: np.ndarray) -> tuple[np.ndarray, float]:
    med = float(np.median(y))
    p05, p95 = np.percentile(y, [5.0, 95.0])
    scale = 0.5 * (p95 - p05)
    if not np.isfinite(scale) or scale <= 1e-9:
        scale = 1.0
    return (y - med) / scale, scale


def estimate_noise(y: np.ndarray) -> float:
    d = np.diff(y)
    if d.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(d)) / np.sqrt(2.0))


def visibility_edges(t: np.ndarray, y: np.ndarray) -> list[tuple[int, int]]:
    """Natural visibility: j is visible from i iff every k in (i, j) lies below
    the line joining i and j. Edges point forward in time."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = t.size
    if n < 2:
        return []
    edges: list[tuple[int, int]] = []
    eps = 1e-12
    for i in range(n - 1):
        dt = t[i + 1 :] - t[i]
        slopes = (y[i + 1 :] - y[i]) / dt
        visible = np.ones(slopes.size, dtype=bool)
        if slopes.size > 1:
            running_max = np.maximum.accumulate(slopes[:-1])
            visible[1:] = slopes[1:] > running_max + eps
        for offset in np.nonzero(visible)[0]:
            edges.append((i, i + 1 + int(offset)))
    return edges


def _detect_events(
    t: np.ndarray, yn: np.ndarray, noise: float
) -> tuple[list[float], list[float], list[str], list[float], list[float]]:
    threshold = max(2.5 * noise, 0.03)
    dt = np.diff(t)
    med_dt = float(np.median(dt)) if dt.size else 1.0

    peaks, pprops = find_peaks(yn, prominence=threshold, width=1)
    troughs, tprops = find_peaks(-yn, prominence=threshold, width=1)

    times: list[float] = [float(t[0]), float(t[-1])]
    values: list[float] = [float(yn[0]), float(yn[-1])]
    kinds: list[str] = ["endpoint", "endpoint"]
    proms: list[float] = [0.0, 0.0]
    widths: list[float] = [0.0, 0.0]

    for k, i in enumerate(peaks):
        times.append(float(t[i]))
        values.append(float(yn[i]))
        kinds.append("peak")
        proms.append(float(pprops["prominences"][k]))
        widths.append(float(pprops["widths"][k]) * med_dt)
    for k, i in enumerate(troughs):
        times.append(float(t[i]))
        values.append(float(yn[i]))
        kinds.append("trough")
        proms.append(float(tprops["prominences"][k]))
        widths.append(float(tprops["widths"][k]) * med_dt)

    order = np.argsort(times, kind="stable")
    return (
        [times[i] for i in order],
        [values[i] for i in order],
        [kinds[i] for i in order],
        [proms[i] for i in order],
        [widths[i] for i in order],
    )


def _insert_support_nodes(
    times: list[float],
    values: list[float],
    kinds: list[str],
    proms: list[float],
    widths: list[float],
    min_gap: float,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    out_t = [times[0]]
    out_y = [values[0]]
    out_k = [kinds[0]]
    out_p = [proms[0]]
    out_w = [widths[0]]
    for i in range(len(times) - 1):
        t0, t1 = times[i], times[i + 1]
        y0, y1 = values[i], values[i + 1]
        gap = t1 - t0
        if gap > min_gap:
            k = int(np.ceil(gap / min_gap)) - 1
            for s in range(1, k + 1):
                frac = s / (k + 1)
                out_t.append(t0 + frac * gap)
                out_y.append(y0 + frac * (y1 - y0))
                out_k.append("support")
                out_p.append(0.0)
                out_w.append(0.0)
        out_t.append(t1)
        out_y.append(y1)
        out_k.append(kinds[i + 1])
        out_p.append(proms[i + 1])
        out_w.append(widths[i + 1])
    return (
        np.asarray(out_t, dtype=float),
        np.asarray(out_y, dtype=float),
        out_k,
        np.asarray(out_p, dtype=float),
        np.asarray(out_w, dtype=float),
    )


def quantify(t: np.ndarray, y: np.ndarray, gap_factor: float = 6.0) -> QuantifiedCurve:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size < 3:
        raise ValueError("need at least three samples")
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, y = t[keep], y[keep]
    if t.size < 3:
        raise ValueError("need at least three samples with distinct times")

    yn, scale = normalize_flux(y)
    noise = estimate_noise(yn)
    med_dt = float(np.median(np.diff(t)))
    min_gap = max(gap_factor * med_dt, 0.0)

    times, values, kinds, proms, widths = _detect_events(t, yn, noise)
    if min_gap > 0:
        nt, ny, nk, nprom, nw = _insert_support_nodes(
            times, values, kinds, proms, widths, min_gap
        )
    else:
        nt, ny, nk = np.asarray(times), np.asarray(values), kinds
        nprom, nw = np.asarray(proms), np.asarray(widths)

    edges = visibility_edges(nt, ny)
    return QuantifiedCurve(
        t=nt,
        y=ny,
        kind=nk,
        prominence=nprom,
        width=nw,
        edges=edges,
        sample_t=t,
        sample_y=yn,
        scale=scale,
        noise=noise,
    )
