import numpy as np

from quantification.features import bin_features, summarize
from quantification.invariance import DEFAULT_TRANSFORMS, check_invariance
from quantification.quantify import quantify
from quantification.scalegraph import scale_features


def _curves(n: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        t = np.sort(rng.uniform(0.0, 60.0, 400))
        y = 1.0 + 0.2 * np.sin(2.0 * np.pi * t / 5.0) + rng.normal(0.0, 0.02, t.size)
        out.append((t, y))
    return out


def _event_features(t, y):
    return list(summarize(quantify(t, y)).values())


def test_gate_detects_a_units_dependent_feature():
    def bad(t, y):
        return [float(t.max() - t.min()), float(np.mean(y))]

    rep = check_invariance(bad, _curves(), name="bad")
    assert not rep.passed
    assert not rep.per_transform["time_dilation_x2"]["passed"]
    assert not rep.per_transform["amplitude_1000x+50"]["passed"]


def test_event_features_pass_the_symmetries():
    rep = check_invariance(_event_features, _curves(), name="events")
    assert rep.per_transform["time_dilation_x2"]["passed"]
    assert rep.per_transform["time_compression_x0.37"]["passed"]
    assert rep.per_transform["time_shift_+137d"]["passed"]
    assert rep.per_transform["amplitude_1000x+50"]["passed"]
    assert rep.per_transform["amplitude_0.001x"]["passed"]


def test_absolute_scales_fail_time_dilation():
    # the multi-scale graph smooths with absolute day scales, so dilating time
    # changes the answer: the gate must catch it
    rep = check_invariance(scale_features, _curves(), name="scale")
    assert not rep.per_transform["time_dilation_x2"]["passed"]


def test_bin_features_pass_amplitude_symmetry():
    rep = check_invariance(
        lambda t, y: list(bin_features(quantify(t, y))), _curves(), name="bins"
    )
    assert rep.per_transform["amplitude_1000x+50"]["passed"]


def test_tolerances_are_respected():
    for tr in DEFAULT_TRANSFORMS:
        assert tr.tolerance > 0
        assert callable(tr.apply)
