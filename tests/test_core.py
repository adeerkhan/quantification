import numpy as np

from quantification.audit import (
    delete_window,
    delete_windows,
    prominent_index,
    prominent_indices,
)
from quantification.features import FEATURE_NAMES, bin_features, summarize
from quantification.models import macro_f1, per_class_f1
from quantification.quantify import quantify
from quantification.synth import CLASSES, generate_cohort, generate_curve


def _curve(seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 50.0, 300))
    y = 1.0 + 0.2 * np.sin(2.0 * np.pi * t / 5.0) + rng.normal(0.0, 0.01, t.size)
    return t, y


def test_summarize_returns_every_named_feature_and_is_finite():
    t, y = _curve()
    f = summarize(quantify(t, y))
    assert list(f.keys()) == FEATURE_NAMES
    assert all(np.isfinite(v) for v in f.values())


def test_bin_features_length():
    t, y = _curve()
    assert bin_features(quantify(t, y)).shape == (66,)


def test_summarize_drop_removes_signal():
    t, y = _curve()
    qc = quantify(t, y)
    sig = [i for i, k in enumerate(qc.kind) if k in ("peak", "trough")]
    full = summarize(qc)
    dropped = summarize(qc, drop=set(sig))
    assert dropped["n_signal_per_sample"] == 0.0
    assert full["n_signal_per_sample"] >= dropped["n_signal_per_sample"]


def test_audit_deletes_the_deepest_trough():
    t, y = _curve()
    qc = quantify(t, y)
    idx = prominent_index(qc, "trough")
    assert idx is not None
    half = 0.05 * (t.max() - t.min())
    reduced = delete_window(qc, idx, half)
    assert reduced is not None
    assert reduced.sample_t.size < qc.sample_t.size
    assert delete_window(qc, idx, 1e9) is None  # nothing left to quantify


def test_prominent_indices_are_a_subset():
    t, y = _curve()
    qc = quantify(t, y)
    idx = prominent_indices(qc, "peak", fraction=0.5)
    peaks = [i for i, k in enumerate(qc.kind) if k == "peak"]
    assert set(idx.tolist()).issubset(peaks)


def test_synth_generates_valid_curves_for_every_class():
    rng = np.random.default_rng(0)
    for label in range(len(CLASSES)):
        c = generate_curve(label, rng, regime="near")
        assert c.label == label and c.t.size == c.y.size and c.t.size > 50
        assert np.all(np.diff(c.t) > 0)


def test_cohort_balances_classes():
    cohort = generate_cohort(3, regime="far", seed=0)
    assert len(cohort) == 3 * len(CLASSES)
    assert all(len({c.label for c in cohort}) == len(CLASSES) for _ in [0])


def test_metric_helpers():
    y = np.array([0, 1, 2, 0])
    p = np.array([0, 1, 2, 1])
    assert 0.0 <= macro_f1(y, p) <= 1.0
    per = per_class_f1(y, p, [0, 1, 2])
    assert len(per) == 3 and per[2] == 1.0
    assert abs(per[0] - 2 / 3) < 1e-9
