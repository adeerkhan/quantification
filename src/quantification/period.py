"""Period selection for unevenly sampled light curves.

A Lomb-Scargle peak is ambiguous by construction: harmonics (P/2, P/3, ...),
sub-harmonics (2P, 3P) and daily aliases (f +/- n cycle/day) all produce
comparable power. ``select`` proposes that candidate family and scores each
member by normalized phase dispersion, which separates a true period from its
harmonics when the folded curve is not self-similar (unequal eclipse depths, for
example).
"""

from __future__ import annotations

import numpy as np
from astropy.timeseries import LombScargle

PMIN_DEFAULT = 0.005
PMAX_DEFAULT = 30.0
MIN_CYCLES = 0.75


def pdm(t: np.ndarray, y: np.ndarray, period: float, n_bins: int = 40) -> float:
    """Normalized phase dispersion (lower is a tighter folded curve)."""
    phase = np.mod(t / period, 1.0)
    bins = np.minimum((phase * n_bins).astype(int), n_bins - 1)
    total = float(np.var(y))
    if total <= 0:
        return 1.0
    num = den = 0.0
    for b in range(n_bins):
        m = bins == b
        n = int(m.sum())
        if n > 1:
            num += (n - 1) * float(np.var(y[m]))
            den += n - 1
    return num / (den * total) if den > 0 else 1.0


def ls_peak(
    t: np.ndarray,
    y: np.ndarray,
    pmin: float = PMIN_DEFAULT,
    pmax: float = PMAX_DEFAULT,
    n_freq: int = 40000,
) -> tuple[float, float]:
    """Strongest periodogram period and its power."""
    freq = np.linspace(1.0 / pmax, 1.0 / pmin, n_freq)
    power = LombScargle(t, y).power(freq, normalization="standard")
    k = int(np.argmax(power))
    return float(1.0 / freq[k]), float(power[k])


def candidates(p0: float, pmin: float = PMIN_DEFAULT, pmax: float = PMAX_DEFAULT) -> list[float]:
    """Harmonics, sub-harmonics and daily aliases around a periodogram peak."""
    f0 = 1.0 / p0
    freqs = [f0, f0 / 2, f0 / 3, f0 * 2, f0 * 3, f0 + 1, f0 - 1, f0 + 2, f0 - 2]
    periods = {1.0 / f for f in freqs if f > 0}
    periods.add(p0)
    return sorted(p for p in periods if pmin <= p <= pmax)


def folded_profile(
    t: np.ndarray, y: np.ndarray, period: float, n_bins: int = 80
) -> np.ndarray:
    """Binned, smoothed folded light curve on [0, 1)."""
    phase = np.mod(t / period, 1.0)
    bins = np.minimum((phase * n_bins).astype(int), n_bins - 1)
    prof = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = bins == b
        if m.any():
            prof[b] = float(np.mean(y[m]))
    idx = np.arange(n_bins)
    good = np.isfinite(prof)
    if good.sum() < 4:
        return np.zeros(n_bins)
    prof = np.interp(idx, idx[good], prof[good])
    # circular smoothing: phase 0 is contiguous with phase 1
    ext = np.concatenate([prof[-1:], prof, prof[:1]])
    return np.convolve(ext, np.ones(3) / 3.0, mode="same")[1:-1]


def minima_depths(profile: np.ndarray, rel_prominence: float = 0.10) -> list[float]:
    """Depths of the significant minima of a folded profile, deepest first."""
    from scipy.signal import find_peaks

    span = float(np.ptp(profile))
    if span <= 0:
        return []
    # roll so the maximum is centred: find_peaks ignores the array endpoints,
    # and a dip at phase 0 otherwise sits in the first and last bins
    shifted = np.roll(profile, profile.size // 2 - int(np.argmax(profile)))
    peaks, _ = find_peaks(-shifted, prominence=rel_prominence * span)
    base = float(np.median(shifted))
    depths = [base - float(shifted[p]) for p in peaks]
    return sorted([d for d in depths if d > 0], reverse=True)


def has_unequal_pair(depths: list[float], min_ratio: float = 0.25) -> bool:
    """Exactly two minima whose depths differ by more than ``min_ratio``."""
    if len(depths) != 2:
        return False
    d1, d2 = depths[0], depths[1]
    return d2 > 0 and (d1 - d2) / d1 > min_ratio


def select(
    t: np.ndarray,
    y: np.ndarray,
    pmin: float = PMIN_DEFAULT,
    pmax: float = PMAX_DEFAULT,
    min_cycles: float = MIN_CYCLES,
    min_depth_ratio: float = 0.25,
) -> tuple[float, float, float]:
    """Return (periodogram period, selected period, selected dispersion).

    Two corrections are applied to the periodogram peak:

    * half-period promotion for eclipsing binaries. If folding at the peak
      shows a single minimum but folding at twice the peak shows two minima of
      *unequal depth*, the peak is the harmonic and twice it is the orbital
      period. A smooth pulsator or a Cepheid shows two minima of equal depth at
      2P (the same cycle repeated), so it is not promoted;
    * daily-alias search. If the peak folds poorly, the aliases f +/- 1 and
      f +/- 2 cycle/day are tried and a clearly better fold wins.
    """
    p0, _ = ls_peak(t, y, pmin, pmax)
    baseline = float(t.max() - t.min())

    p_sel = p0
    if len(minima_depths(folded_profile(t, y, p0))) <= 1:
        # only the 2P promotion is physically motivated: a pulsator repeats its
        # own cycle at any multiple, so 3P would fit equally and must be refused
        cand = 2.0 * p0
        if cand <= pmax and baseline / cand >= min_cycles:
            if has_unequal_pair(minima_depths(folded_profile(t, y, cand)), min_depth_ratio):
                p_sel = cand

    s_sel = pdm(t, y, p_sel)
    if s_sel > 0.35:  # poor fold: try the daily aliases
        f0 = 1.0 / p0
        for f in (f0 + 1, f0 - 1, f0 + 2, f0 - 2):
            if f <= 0:
                continue
            p = 1.0 / f
            if not (pmin <= p <= pmax) or baseline / p < min_cycles:
                continue
            s = pdm(t, y, p)
            if s < s_sel * 0.9:
                p_sel, s_sel = p, s
    return p0, p_sel, s_sel
