import numpy as np

from quantification.period import (
    candidates,
    harmonic_log_evidence,
    ls_peak,
    pdm,
    period_posterior,
    period_posterior_generative,
    select,
    select_generative,
    select_posterior,
)


def _eclipsing(t: np.ndarray, period: float, depth1: float = 0.5, depth2: float = 0.15):
    phase = np.mod(t / period, 1.0)
    d = np.minimum(phase, 1.0 - phase)

    def dip(center, width):
        x = np.abs(((phase - center + 0.5) % 1.0) - 0.5)
        return np.exp(-0.5 * (x / width) ** 2)

    return 1.0 - depth1 * dip(0.0, 0.03) - depth2 * dip(0.5, 0.03)


def test_pdm_prefers_the_true_period():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0.0, 40.0, 2000))
    y = _eclipsing(t, 2.0) + rng.normal(0.0, 0.005, t.size)
    assert pdm(t, y, 2.0) < pdm(t, y, 1.0)


def test_select_recovers_period_from_a_half_period_peak():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0.0, 40.0, 3000))
    y = _eclipsing(t, 2.0) + rng.normal(0.0, 0.004, t.size)
    p0, psel, _ = select(t, y, pmin=0.01, pmax=30.0)
    # the periodogram peak may sit at P or P/2; the selected period must be P
    assert abs(psel - 2.0) / 2.0 < 0.05
    assert abs(p0 - 2.0) / 2.0 < 0.05 or abs(p0 - 1.0) / 1.0 < 0.05


def test_candidates_include_harmonics_and_aliases():
    p0 = 2.0
    cands = candidates(p0, pmin=0.01, pmax=30.0)
    assert any(abs(p - 1.0) < 1e-9 for p in cands)      # P/2 harmonic
    assert any(abs(p - 4.0) < 1e-9 for p in cands)      # 2P sub-harmonic
    assert any(abs(p - 1.0 / 1.5) < 1e-6 for p in cands)  # daily alias f0+1 -> 1/1.5
    assert all(0.01 <= p <= 30.0 for p in cands)


def test_ls_peak_matches_a_known_sinusoid():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0.0, 50.0, 1500))
    y = np.sin(2.0 * np.pi * t / 3.5) + rng.normal(0.0, 0.01, t.size)
    p, power = ls_peak(t, y, pmin=0.05, pmax=30.0)
    assert abs(p - 3.5) / 3.5 < 0.02
    assert power > 0.5


def test_select_does_not_promote_a_smooth_pulsator():
    # a pure sinusoid must not be pushed to 2P or 3P by the harmonic search
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0.0, 60.0, 2000))
    y = np.sin(2.0 * np.pi * t / 6.0) + rng.normal(0.0, 0.01, t.size)
    _, psel, _ = select(t, y, pmin=0.05, pmax=30.0)
    assert abs(psel - 6.0) / 6.0 < 0.03


def test_posterior_is_normalized():
    rng = np.random.default_rng(4)
    t = np.sort(rng.uniform(0.0, 40.0, 800))
    y = np.sin(2.0 * np.pi * t / 2.5) + rng.normal(0.0, 0.02, t.size)
    post = period_posterior(t, y, pmin=0.05, pmax=30.0)
    assert abs(sum(p for _, p in post) - 1.0) < 1e-6
    assert all(q >= 0 for _, q in post)


def test_posterior_prefers_true_period_for_a_pulsator_and_an_eclipse():
    rng = np.random.default_rng(5)
    t = np.sort(rng.uniform(0.0, 60.0, 2500))

    pulsator = np.sin(2.0 * np.pi * t / 6.0) + rng.normal(0.0, 0.01, t.size)
    p, prob, _ = select_posterior(t, pulsator, pmin=0.05, pmax=30.0)
    assert abs(p - 6.0) / 6.0 < 0.03 and prob > 0.5

    eclipse = _eclipsing(t, 2.0) + rng.normal(0.0, 0.004, t.size)
    p, prob, second = select_posterior(t, eclipse, pmin=0.01, pmax=30.0)
    assert abs(p - 2.0) / 2.0 < 0.05
    assert prob > second


def test_generative_posterior_is_normalized_and_prefers_the_true_period():
    rng = np.random.default_rng(7)
    t = np.sort(rng.uniform(0.0, 60.0, 2500))

    pulsator = np.sin(2.0 * np.pi * t / 6.0) + rng.normal(0.0, 0.01, t.size)
    post = period_posterior_generative(t, pulsator, pmin=0.05, pmax=30.0)
    assert abs(sum(q for _, q in post) - 1.0) < 1e-6
    p, prob, _ = select_generative(t, pulsator, pmin=0.05, pmax=30.0)
    assert abs(p - 6.0) / 6.0 < 0.03

    eclipse = _eclipsing(t, 2.0) + rng.normal(0.0, 0.004, t.size)
    p, _, _ = select_generative(t, eclipse, pmin=0.01, pmax=30.0)
    assert abs(p - 2.0) / 2.0 < 0.05


def test_generative_evidence_penalises_extra_harmonics():
    # a pure sinusoid should not prefer a period that needs many harmonics
    rng = np.random.default_rng(8)
    t = np.sort(rng.uniform(0.0, 60.0, 2000))
    y = np.sin(2.0 * np.pi * t / 3.0) + rng.normal(0.0, 0.01, t.size)
    ev_true = harmonic_log_evidence(t, y, 3.0, n_harmonics=1)
    ev_double = harmonic_log_evidence(t, y, 6.0, n_harmonics=1)
    assert ev_true > ev_double
