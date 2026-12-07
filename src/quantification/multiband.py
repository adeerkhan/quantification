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
N_EXTRA = 2


@dataclass
class MultiCurve:
    object_id: int
    label: int
    bands: dict[int, tuple[np.ndarray, np.ndarray]]


def _observed_peak(t: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(t)
    t, y = t[order], y[order]
    n = y.size
    k = min(9, max(3, 2 * (n // 10) + 1))
    if n >= 3:
        smooth = pd.Series(y).rolling(k, center=True, min_periods=1).median().to_numpy()
    else:
        smooth = y
    return float(t[int(np.argmax(smooth))])


def windowed_bands(
    g: pd.DataFrame, window: float = 150.0, min_points: int = 3
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """One fixed-width window around the brightest smoothed detection.

    This removes the observing-baseline confound: every object is compared on
    the same 150-day evidence, not on how many seasons its host was observed.
    """
    g = g.sort_values("mjd")
    t_all = g["mjd"].to_numpy(dtype=float)
    y_all = g["flux"].to_numpy(dtype=float)
    peak = _observed_peak(t_all, y_all)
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
        bands = windowed_bands(groups[oid], window=window, min_points=min_points)
        if len(bands) >= min_bands:
            per_label[label].append(MultiCurve(int(oid), label, bands))

    curves = [c for items in per_label.values() for c in items]
    rng.shuffle(curves)
    return curves


def band_feature_names() -> list[str]:
    names = [f"{BAND_NAMES[b]}_{name}" for b in BANDS for name in FEATURE_NAMES]
    return names + ["n_bands", "n_detections"]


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
            xc[drop, b * BLOCK : (b + 1) * BLOCK] = np.nan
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
        x[absent, b * BLOCK : (b + 1) * BLOCK] = np.nan
    values = model.predict_proba(x)[:, class_index]
    return shapley_from_values(values, n_players)
