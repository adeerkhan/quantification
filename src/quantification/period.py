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
# the folded-curve model is a smoothed binned profile, so its residuals are not
# independent Gaussian noise; the likelihood ratio is tempered to keep the
# posterior honest instead of collapsing to 1 on a 2% residual difference
LIKELIHOOD_TEMPERATURE = 10.0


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


def folded_model(
    t: np.ndarray, y: np.ndarray, period: float, n_bins: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """Binned folded curve, circularly interpolated to any phase."""
    phase = np.mod(t / period, 1.0)
    bins = np.minimum((phase * n_bins).astype(int), n_bins - 1)
    centers = (np.arange(n_bins) + 0.5) / n_bins
    prof = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = bins == b
        if m.any():
            prof[b] = float(np.mean(y[m]))
    good = np.isfinite(prof)
    if good.sum() < 4:
        return centers, np.zeros(n_bins)
    prof = np.interp(centers, centers[good], prof[good])
    ext = np.concatenate([prof[-1:], prof, prof[:1]])
    prof = np.convolve(ext, np.ones(3) / 3.0, mode="same")[1:-1]
    return centers, prof


def rss_at(t: np.ndarray, y: np.ndarray, period: float, n_bins: int = 60) -> float:
    centers, prof = folded_model(t, y, period, n_bins)
    phase = np.mod(t / period, 1.0)
    model = np.interp(phase, centers, prof, period=1.0)
    return float(np.sum((y - model) ** 2))


def period_posterior(
    t: np.ndarray,
    y: np.ndarray,
    pmin: float = PMIN_DEFAULT,
    pmax: float = PMAX_DEFAULT,
    min_cycles: float = MIN_CYCLES,
    n_bins: int = 60,
    temperature: float = LIKELIHOOD_TEMPERATURE,
) -> list[tuple[float, float]]:
    """Posterior over the candidate period family, sorted by probability.

    **Validated only on synthetic data.** On real TESS curves the probabilities
    are badly overconfident (100 of 103 curves claim >= 95% confidence at 53%
    accuracy), because the folded-profile likelihood is misspecified. Use the
    posterior for exploration; use ``select`` (phase dispersion + the
    unequal-depth rule) for the point estimate.

    The likelihood is the folded-curve residual with a Gaussian BIC penalty for
    the bin count, tempered to acknowledge model misspecification. A log-uniform
    prior (-ln P) breaks the exact degeneracy between a period and its multiples.
    """
    n = t.size
    p0, _ = ls_peak(t, y, pmin, pmax)
    baseline = float(t.max() - t.min())
    cands = [p for p in candidates(p0, pmin, pmax) if baseline / p >= min_cycles]
    if not cands:
        return [(p0, 1.0)]
    rss = {}
    n_params = {}
    p_min_cand = min(cands)
    for p in cands:
        # equal resolution per cycle across candidates: bins scale with period,
        # otherwise folding at 2P would be penalised by binning alone. The extra
        # parameters are then paid for in the BIC below.
        nb = int(np.clip(round(n_bins * p / p_min_cand), 16, 400))
        rss[p] = rss_at(t, y, p, nb)
        n_params[p] = nb
    best = min(rss.values())
    if best <= 0:
        best = 1e-12
    # Gaussian BIC: n ln(RSS/n) + k ln(n). k varies with the candidate, so this
    # is what stops longer periods from winning on extra bins alone.
    bic = {p: n * np.log(max(rss[p], 1e-12) / n) + n_params[p] * np.log(n) for p in cands}
    bic_min = min(bic.values())
    scores = np.array([-0.5 * (bic[p] - bic_min) / temperature - np.log(p) for p in cands])
    scores -= scores.max()
    prob = np.exp(scores)
    prob /= prob.sum()
    order = np.argsort(-prob)
    return [(float(cands[i]), float(prob[i])) for i in order]


def select_posterior(
    t: np.ndarray, y: np.ndarray, **kwargs
) -> tuple[float, float, float]:
    """Return (selected period, its probability, second candidate probability)."""
    post = period_posterior(t, y, **kwargs)
    second = post[1][1] if len(post) > 1 else 0.0
    return post[0][0], post[0][1], second


def harmonic_log_evidence(
    t: np.ndarray,
    y: np.ndarray,
    period: float,
    n_harmonics: int = 3,
    alpha: float | None = None,
    sigma: float | None = None,
) -> float:
    """Marginal log-likelihood of a truncated Fourier series at ``period``.

    The series y(t) = a0 + sum_k a_k cos(2 pi k t/P) + b_k sin(2 pi k t/P) has
    Gaussian priors on its coefficients and Gaussian noise, so the coefficients
    are integrated out analytically. The evidence then penalises harmonics
    automatically: a period that needs four harmonics to fit pays for them,
    which a residual BIC over bin counts does not do correctly.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    y = y - y.mean()
    n = y.size
    omega = 2.0 * np.pi / period
    cols = [np.ones(n)]
    for k in range(1, n_harmonics + 1):
        cols.append(np.cos(k * omega * t))
        cols.append(np.sin(k * omega * t))
    X = np.column_stack(cols)
    p = X.shape[1]

    if sigma is None:
        d = np.diff(y)
        sigma = 1.4826 * float(np.median(np.abs(d))) / np.sqrt(2.0) if d.size else 0.0
        sigma = max(sigma, 1e-6)
    if alpha is None:
        alpha = 1.0 / max(float(np.var(y)), 1e-12)

    A = alpha * np.eye(p) + (X.T @ X) / sigma**2
    b = (X.T @ y) / sigma**2
    sign, logdet = np.linalg.slogdet(A)
    if sign <= 0:
        return -np.inf
    quad = float(y @ y) / sigma**2 - float(b @ np.linalg.solve(A, b))
    return -0.5 * (n * np.log(2.0 * np.pi * sigma**2) + logdet - p * np.log(alpha) + quad)


def period_posterior_generative(
    t: np.ndarray,
    y: np.ndarray,
    pmin: float = PMIN_DEFAULT,
    pmax: float = PMAX_DEFAULT,
    min_cycles: float = MIN_CYCLES,
    n_harmonics: int = 3,
) -> list[tuple[float, float]]:
    """Posterior over the candidate family from the harmonic-model evidence.

    **Two documented limits, both measured on real TESS.** First, the Fourier
    basis at P nests 2/P as a harmonic, so the evidence cannot distinguish P
    from P/2 or 2P; the harmonic choice is therefore delegated to the physical
    unequal-minima rule and the superseded base period is dropped. Second, the
    probabilities remain overconfident (all 103 curves land at >= 95%
    confidence) because the noise is estimated from first differences and the
    model is still approximate. Point accuracy is 0.59, versus 0.65 for
    ``select``, so this is a research instrument, not the production estimate.
    """
    p0, _ = ls_peak(t, y, pmin, pmax)
    baseline = float(t.max() - t.min())
    cands = [p for p in candidates(p0, pmin, pmax) if baseline / p >= min_cycles]
    if not cands:
        return [(p0, 1.0)]
    # longer multiples are exactly degenerate for any periodic signal: the
    # Fourier basis at P contains 2/P as a harmonic, so evidence always favours
    # the shortest period. Only the physical rule may promote to 2P, and when it
    # does the base period is dropped so it cannot win by nesting.
    promote = None
    if len(minima_depths(folded_model(t, y, p0)[1])) <= 1:
        cand2 = 2.0 * p0
        if cand2 <= pmax and baseline / cand2 >= min_cycles and has_unequal_pair(
            minima_depths(folded_model(t, y, cand2)[1])
        ):
            promote = cand2
    eligible = []
    for p in cands:
        if promote is not None and abs(p / p0 - 1.0) < 0.02:
            continue  # superseded harmonic
        if p <= p0 * 1.05 or p == promote:
            eligible.append(p)
    cands = eligible or [p0]
    logev = np.array([harmonic_log_evidence(t, y, p, n_harmonics) for p in cands])
    scores = logev - np.log(np.asarray(cands))
    scores -= scores.max()
    prob = np.exp(scores)
    prob /= prob.sum()
    order = np.argsort(-prob)
    return [(float(cands[i]), float(prob[i])) for i in order]


def select_generative(
    t: np.ndarray, y: np.ndarray, **kwargs
) -> tuple[float, float, float]:
    post = period_posterior_generative(t, y, **kwargs)
    return post[0][0], post[0][1], (post[1][1] if len(post) > 1 else 0.0)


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
    if len(minima_depths(folded_model(t, y, p0)[1])) <= 1:
        # only the 2P promotion is physically motivated: a pulsator repeats its
        # own cycle at any multiple, so 3P would fit equally and must be refused
        cand = 2.0 * p0
        if cand <= pmax and baseline / cand >= min_cycles:
            if has_unequal_pair(minima_depths(folded_model(t, y, cand)[1]), min_depth_ratio):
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
