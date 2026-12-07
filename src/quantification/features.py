"""Interpretable summary features of a quantified light curve.

Two representations are produced:

* ``summarize`` - features of the sparse event set (the "quantified" view).
* ``bin_features`` - a dense 64-bin resampling of the curve (the baseline).

``summarize`` accepts a ``drop`` set of node indices, so an event can be
removed and the features rebuilt: the hook the deletion audit uses.
"""

from __future__ import annotations

import numpy as np

from .quantify import QuantifiedCurve

_EPS = 1e-9
_N_BINS = 64

FEATURE_NAMES = [
    "n_signal_per_sample",
    "peak_share",
    "prominence_max",
    "prominence_mean",
    "prominence_std",
    "trough_share",
    "prominence_parity_gap",
    "spacing_median_norm",
    "spacing_cv",
    "flux_std",
    "flux_skew",
    "flux_kurt",
    "flux_abs_p99",
    "flux_above_1_frac",
    "frac_above_half",
    "frac_below_half",
    "autocorr_peak",
    "autocorr_lag_frac",
    "slope_asymmetry",
    "zero_cross_rate",
    "max_run_frac",
    "prominence_snr_max",
    "width_max_norm",
    "coverage",
    "gap_max_frac",
    "gap_median_norm",
]


def _resample(qc: QuantifiedCurve, n: int = 128) -> np.ndarray:
    grid = np.linspace(qc.sample_t[0], qc.sample_t[-1], n)
    return np.interp(grid, qc.sample_t, qc.sample_y)


def _safe(value: float, default: float = 0.0) -> float:
    value = float(value)
    return value if np.isfinite(value) else default


def summarize(
    qc: QuantifiedCurve, drop: frozenset[int] | set[int] = frozenset()
) -> dict[str, float]:
    kinds = np.asarray(qc.kind)
    sig = np.isin(kinds, ("peak", "trough"))
    if drop:
        sig[np.fromiter(drop, dtype=int, count=len(drop))] = False

    span = float(qc.sample_t[-1] - qc.sample_t[0]) + _EPS
    ts, ys = qc.sample_t, qc.sample_y
    n_sig = int(sig.sum())
    n_samp = int(ts.size)

    peak_mask = sig & (kinds == "peak")
    trough_mask = sig & (kinds == "trough")
    p_sig = qc.prominence[sig]
    p_sum = float(p_sig.sum()) + _EPS

    peak_share = float(peak_mask.sum()) / max(n_sig, 1)
    trough_share = float(qc.prominence[trough_mask].sum()) / p_sum
    parity_gap = (
        abs(float(p_sig[0::2].mean()) - float(p_sig[1::2].mean())) / (float(p_sig.mean()) + _EPS)
        if n_sig >= 4
        else 0.0
    )

    # Spacing of the more prominent half of the events, normalized by span.
    if n_sig >= 4:
        n_major = max(3, n_sig // 2)
        major_idx = np.argsort(p_sig)[::-1][:n_major]
        major_t = np.sort(qc.t[sig][major_idx])
        dts = np.diff(major_t)
    else:
        dts = np.zeros(0)
    spacing_median_norm = float(np.median(dts)) / span if dts.size else 0.0
    spacing_cv = float(np.std(dts) / (np.mean(dts) + _EPS)) if dts.size >= 2 else 0.0

    mean = float(ys.mean())
    std = float(ys.std())
    z = (ys - mean) / (std + _EPS)
    flux_skew = float(np.mean(z**3))
    flux_kurt = float(np.mean(z**4) - 3.0)

    # Autocorrelation of the resampled curve: periodicity without a periodogram.
    yi = _resample(qc, 128)
    yi = yi - yi.mean()
    ac = np.correlate(yi, yi, mode="full")[yi.size - 1 :]
    ac = ac / (ac[0] + _EPS)
    lo, hi = 2, ac.size // 2
    if hi > lo and np.isfinite(ac[lo:hi]).all():
        k = int(np.argmax(ac[lo:hi]))
        autocorr_peak = float(ac[lo + k])
        autocorr_lag_frac = float((lo + k) / ac.size)
    else:
        autocorr_peak = autocorr_lag_frac = 0.0

    d = np.diff(yi)
    rise = max(float(d.max()), 0.0)
    fall = max(-float(d.min()), 0.0)
    slope_asymmetry = float(np.log((rise + _EPS) / (fall + _EPS)))

    hi = yi > 0.25
    lo = yi < -0.25

    def longest_run(mask: np.ndarray) -> int:
        best = run = 0
        for flag in mask:
            run = run + 1 if flag else 0
            best = max(best, run)
        return best

    max_run_frac = max(longest_run(hi), longest_run(lo)) / yi.size
    state = np.where(hi, 1, np.where(lo, -1, 0))
    nz = state[state != 0]
    zero_cross_rate = float(np.mean(nz[1:] != nz[:-1])) if nz.size > 1 else 0.0

    if n_sig:
        top = int(np.argmax(qc.prominence * sig))
        prominence_snr_max = float(qc.prominence[top]) / max(qc.noise, 1e-3)
        width_max_norm = float(qc.width[top]) / span
    else:
        prominence_snr_max = width_max_norm = 0.0

    dt = np.diff(ts)
    med_dt = float(np.median(dt)) if dt.size else span
    coverage = min(1.0, float(ts.size) * med_dt / span)
    gap_max_frac = float(dt.max()) / span if dt.size else 0.0
    gap_median_norm = med_dt / span

    values = {
        "n_signal_per_sample": n_sig / max(n_samp, 1),
        "peak_share": peak_share,
        "prominence_max": _safe(p_sig.max()) if n_sig else 0.0,
        "prominence_mean": _safe(p_sig.mean()) if n_sig else 0.0,
        "prominence_std": _safe(p_sig.std()) if n_sig else 0.0,
        "trough_share": trough_share,
        "prominence_parity_gap": parity_gap,
        "spacing_median_norm": spacing_median_norm,
        "spacing_cv": spacing_cv,
        "flux_std": std,
        "flux_skew": _safe(flux_skew),
        "flux_kurt": _safe(flux_kurt),
        "flux_abs_p99": float(np.percentile(np.abs(ys), 99.0)),
        "flux_above_1_frac": float(np.mean(np.abs(ys) > 1.0)),
        "frac_above_half": float(np.mean(ys > 0.5)),
        "frac_below_half": float(np.mean(ys < -0.5)),
        "autocorr_peak": autocorr_peak,
        "autocorr_lag_frac": autocorr_lag_frac,
        "slope_asymmetry": _safe(slope_asymmetry),
        "zero_cross_rate": _safe(zero_cross_rate),
        "max_run_frac": _safe(max_run_frac),
        "prominence_snr_max": _safe(prominence_snr_max),
        "width_max_norm": _safe(width_max_norm),
        "coverage": coverage,
        "gap_max_frac": gap_max_frac,
        "gap_median_norm": gap_median_norm,
    }
    return values


def bin_features(qc: QuantifiedCurve, n_bins: int = _N_BINS) -> np.ndarray:
    grid = np.linspace(qc.sample_t[0], qc.sample_t[-1], n_bins)
    yi = np.interp(grid, qc.sample_t, qc.sample_y)
    span = float(qc.sample_t[-1] - qc.sample_t[0]) + _EPS
    dt = np.diff(qc.sample_t)
    med_dt = float(np.median(dt))
    coverage = min(1.0, float(qc.sample_t.size) * med_dt / span)
    return np.concatenate([yi, [coverage, float(np.log(med_dt / span + _EPS))]])
