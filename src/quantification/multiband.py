"""Multi-band light curves: PLAsTiCC passbands as the 'lead' axis.

Each object keeps one curve per passband (the best analogy to ECG leads).
Features are computed per band, so a missing band is a NaN block and the
classifier can learn from whatever bands are available.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, summarize
from .quantify import QuantifiedCurve, quantify

BANDS = (0, 1, 2, 3, 4, 5)
BAND_NAMES = {0: "u", 1: "g", 2: "r", 3: "i", 4: "z", 5: "Y"}
BLOCK = len(FEATURE_NAMES)
COLOR_PAIRS = [(i, j) for i in BANDS for j in BANDS if i < j]
COLOR_OFFSET = len(BANDS) * BLOCK
COUNT_OFFSET = COLOR_OFFSET + len(COLOR_PAIRS)
N_EXTRA = 2 + len(COLOR_PAIRS) + len(BANDS)


@dataclass
class MultiCurve:
    object_id: int
    label: int
    bands: dict[int, tuple[np.ndarray, np.ndarray]]


def clean_points(
    y: np.ndarray, err: np.ndarray, k_mad: float = 10.0, k_err: float = 10.0
) -> np.ndarray:
    """Keep-mask for isolated flux spikes.

    A point is dropped only when it disagrees with the chord through its two
    neighbours by more than both ``k_mad`` robust spreads and ``k_err`` times
    its own uncertainty. Comparing with the chord, not a rolling median, keeps
    smooth monotone trends (a supernova rise) while removing the catastrophic
    single-point outliers PLAsTiCC contains. The worst point is dropped first
    and the scale is recomputed, so one spike cannot hide behind the spread it
    creates itself. Endpoints are never dropped: they anchor the graph.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    keep = np.ones(n, dtype=bool)
    if n < 4:
        return keep
    err = np.asarray(err, dtype=float)
    max_drop = max(1, n // 5)
    dropped = 0
    while dropped < max_drop:
        idx = np.nonzero(keep)[0]
        if idx.size < 4:
            break
        yy = y[idx]
        resid = yy[1:-1] - 0.5 * (yy[:-2] + yy[2:])
        # local roughness from consecutive differences: one spike cannot
        # inflate it the way it inflates the spread of the residuals
        noise = 1.4826 * float(np.median(np.abs(np.diff(yy)))) / np.sqrt(2.0)
        thr = np.maximum(k_mad * noise, k_err * err[idx][1:-1])
        score = np.abs(resid) / np.maximum(thr, 1e-12)
        j = int(np.argmax(score))
        if score[j] <= 1.0:
            break
        keep[idx[1:-1][j]] = False
        dropped += 1
    return keep


def _observed_peak(t: np.ndarray, y: np.ndarray, err: np.ndarray | None = None) -> float:
    order = np.argsort(t)
    t, y = t[order], y[order]
    n = y.size
    k = min(9, max(3, 2 * (n // 10) + 1))
    if n >= 3 and err is not None:
        # Inverse-variance weighted local mean: bright, precise detections
        # decide the window centre.
        w = 1.0 / (np.asarray(err, dtype=float)[order] ** 2 + 1e-12)
        num = pd.Series(y * w).rolling(k, center=True, min_periods=1).sum()
        den = pd.Series(w).rolling(k, center=True, min_periods=1).sum()
        smooth = (num / den).to_numpy()
    elif n >= 3:
        smooth = pd.Series(y).rolling(k, center=True, min_periods=1).median().to_numpy()
    else:
        smooth = y
    return float(t[int(np.argmax(smooth))])


def windowed_bands(
    g: pd.DataFrame,
    window: float = 150.0,
    min_points: int = 3,
    clean: bool = False,
    weighted_peak: bool = False,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """One fixed-width window around the brightest smoothed detection.

    This removes the observing-baseline confound: every object is compared on
    the same 150-day evidence, not on how many seasons its host was observed.
    ``clean`` drops catastrophic outliers per passband first and ``weighted_peak``
    makes the window centre an inverse-variance weighted peak; both are available
    but off by default: an ablation showed no macro-F1 gain (see README).
    """
    g = g.sort_values("mjd")
    if clean:
        cleaned = []
        for b in BANDS:
            gb = g[g["passband"] == b]
            if len(gb):
                keep = clean_points(
                    gb["flux"].to_numpy(dtype=float),
                    gb["flux_err"].to_numpy(dtype=float),
                )
                cleaned.append(gb[keep])
        g = pd.concat(cleaned).sort_values("mjd") if cleaned else g
    t_all = g["mjd"].to_numpy(dtype=float)
    y_all = g["flux"].to_numpy(dtype=float)
    e_all = g["flux_err"].to_numpy(dtype=float) if weighted_peak else None
    peak = _observed_peak(t_all, y_all, e_all)
    w = g[(g["mjd"] >= peak - window / 2) & (g["mjd"] <= peak + window / 2)]
    bands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for b in BANDS:
        gb = w[w["passband"] == b]
        if len(gb) < min_points:
            continue
        bands[b] = (
            gb["mjd"].to_numpy(dtype=float) - peak,
            gb["flux"].to_numpy(dtype=float),
        )
    return bands


def curves_multiband(
    lc: pd.DataFrame,
    meta: pd.DataFrame,
    targets: list[int],
    n_per_class: int = 180,
    min_bands: int = 3,
    min_points: int = 3,
    window: float = 150.0,
    seed: int = 0,
    clean: bool = False,
    weighted_peak: bool = False,
) -> list[MultiCurve]:
    """Objects with at least ``min_bands`` passbands holding ``min_points``
    real detections each."""
    targets = sorted(targets)
    label_of = {t: i for i, t in enumerate(targets)}
    meta = meta[meta["true_target"].isin(targets)].copy()
    meta["label"] = meta["true_target"].map(label_of)
    wanted = set(meta["object_id"].tolist())

    det = lc[(lc["object_id"].isin(wanted)) & (lc["detected_bool"] == 1)]
    groups = dict(tuple(det.groupby("object_id", sort=False)))
    label_of_id = dict(zip(meta["object_id"], meta["label"]))

    rng = np.random.default_rng(seed)
    ids = np.array(sorted(groups))
    rng.shuffle(ids)

    per_label: dict[int, list[MultiCurve]] = {lab: [] for lab in label_of.values()}
    for oid in ids:
        label = int(label_of_id[oid])
        if len(per_label[label]) >= n_per_class:
            continue
        bands = windowed_bands(
            groups[oid],
            window=window,
            min_points=min_points,
            clean=clean,
            weighted_peak=weighted_peak,
        )
        if len(bands) >= min_bands:
            per_label[label].append(MultiCurve(int(oid), label, bands))

    curves = [c for items in per_label.values() for c in items]
    rng.shuffle(curves)
    return curves


def band_feature_names() -> list[str]:
    names = [f"{BAND_NAMES[b]}_{name}" for b in BANDS for name in FEATURE_NAMES]
    names += [f"color_{BAND_NAMES[i]}_{BAND_NAMES[j]}" for i, j in COLOR_PAIRS]
    names += [f"n_det_{BAND_NAMES[b]}" for b in BANDS]
    return names + ["n_bands", "n_detections"]


def _color_block(bands: dict[int, tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """log10 median-flux ratios between bands: the colour the per-band
    normalization destroys. Brightness cancels in the ratio; a band whose
    median flux is not positive carries no colour information (NaN)."""
    log_med: dict[int, float] = {}
    for b, (_, y) in bands.items():
        m = float(np.median(y))
        if np.isfinite(m) and m > 0:
            log_med[b] = float(np.log10(m))
    return [
        log_med[i] - log_med[j] if i in log_med and j in log_med else np.nan
        for i, j in COLOR_PAIRS
    ]


def mask_band(x: np.ndarray, b: int, rows: np.ndarray | slice = slice(None)) -> None:
    """Remove every trace of band ``b`` from the selected rows of ``x``."""
    x[rows, b * BLOCK : (b + 1) * BLOCK] = np.nan
    for k, (i, j) in enumerate(COLOR_PAIRS):
        if b in (i, j):
            x[rows, COLOR_OFFSET + k] = np.nan
    x[rows, COUNT_OFFSET + b] = np.nan


def band_feature_matrix(
    curves: list[MultiCurve],
) -> tuple[np.ndarray, dict[tuple[int, int], QuantifiedCurve]]:
    x = np.full((len(curves), len(BANDS) * BLOCK + N_EXTRA), np.nan)
    qcs: dict[tuple[int, int], QuantifiedCurve] = {}
    for i, curve in enumerate(curves):
        n_points = 0
        for b, (t, y) in curve.bands.items():
            qc = quantify(t, y)
            qcs[(i, b)] = qc
            x[i, b * BLOCK : (b + 1) * BLOCK] = list(summarize(qc).values())
            n_points += int(t.size)
            x[i, COUNT_OFFSET + b] = t.size
        x[i, COLOR_OFFSET : COUNT_OFFSET] = _color_block(curve.bands)
        x[i, -2] = len(curve.bands)
        x[i, -1] = n_points
    return x, qcs


def with_band_dropout(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    copies: int = 3,
    p: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [x], [y]
    for _ in range(copies):
        xc = x.copy()
        for b in BANDS:
            drop = rng.random(len(x)) < p
            if drop.any():
                mask_band(xc, b, drop)
        xs.append(xc)
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


_SHAPLEY_WEIGHTS: dict[int, float] = {}


def shapley_from_values(values: np.ndarray, n_players: int = len(BANDS)) -> np.ndarray:
    """Exact Shapley values from coalition values indexed by bit mask."""
    if not _SHAPLEY_WEIGHTS:
        for s in range(n_players):
            _SHAPLEY_WEIGHTS[s] = (
                factorial(s) * factorial(n_players - s - 1) / factorial(n_players)
            )
    phi = np.zeros(n_players)
    for b in range(n_players):
        bit = 1 << b
        for mask in range(1 << n_players):
            if mask & bit:
                continue
            phi[b] += _SHAPLEY_WEIGHTS[mask.bit_count()] * (
                values[mask | bit] - values[mask]
            )
    return phi


def band_shapley(
    model, row: np.ndarray, class_index: int, n_players: int = len(BANDS)
) -> np.ndarray:
    """Exact Shapley over bands for one object's true-class probability.

    Absent bands are masked with NaN, which the dropout-trained model handles.
    """
    masks = np.arange(1 << n_players)
    x = np.tile(row, (masks.size, 1))
    for b in range(n_players):
        absent = (masks & (1 << b)) == 0
        if absent.any():
            mask_band(x, b, absent)
    values = model.predict_proba(x)[:, class_index]
    return shapley_from_values(values, n_players)
