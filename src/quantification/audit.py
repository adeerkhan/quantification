"""Deletion audit: how much does the prediction depend on a chosen event?"""

from __future__ import annotations

import numpy as np

from .quantify import QuantifiedCurve, quantify


def prominent_index(qc: QuantifiedCurve, kind: str = "trough") -> int | None:
    """Index of the most prominent event of a kind (default: the deepest dip)."""
    kinds = np.asarray(qc.kind)
    idx = np.where(kinds == kind)[0]
    if idx.size == 0:
        idx = np.where(np.isin(kinds, ("peak", "trough")))[0]
    if idx.size == 0:
        return None
    return int(idx[np.argmax(qc.prominence[idx])])


def random_signal_index(
    qc: QuantifiedCurve, rng: np.random.Generator, exclude: int | None = None
) -> int | None:
    idx = np.where(np.isin(np.asarray(qc.kind), ("peak", "trough")))[0]
    if exclude is not None:
        idx = idx[idx != exclude]
    if idx.size == 0:
        return None
    return int(rng.choice(idx))


def delete_window(
    qc: QuantifiedCurve, event_idx: int, half_width: float
) -> QuantifiedCurve | None:
    """Remove every sample within half_width of an event, then quantify again.

    This mirrors LYNX-ECG's structural deletion: the waveform region goes away,
    the remaining curve is reprocessed, and the model scores the new curve.
    """
    return delete_windows(qc, [event_idx], half_width)


def delete_windows(
    qc: QuantifiedCurve, event_indices, half_width: float
) -> QuantifiedCurve | None:
    keep = np.ones(qc.sample_t.size, dtype=bool)
    for idx in event_indices:
        keep &= np.abs(qc.sample_t - qc.t[idx]) > half_width
    if keep.sum() < 3:
        return None
    return quantify(qc.sample_t[keep], qc.sample_y[keep])


def prominent_indices(
    qc: QuantifiedCurve, kind: str = "trough", fraction: float = 0.5
) -> np.ndarray:
    """Every event of a kind at least ``fraction`` as prominent as the strongest."""
    idx = np.where(np.asarray(qc.kind) == kind)[0]
    if idx.size == 0:
        return idx
    return idx[qc.prominence[idx] >= fraction * qc.prominence[idx].max()]
