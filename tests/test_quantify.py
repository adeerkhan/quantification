import numpy as np
import pytest

from quantification.features import summarize
from quantification.quantify import quantify, visibility_edges
from quantification.synth import generate_curve


def _bruteforce_edges(t, y):
    n = len(t)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            line = y[i] + (y[j] - y[i]) * (t[i + 1 : j] - t[i]) / (t[j] - t[i]) if j > i + 1 else np.array([])
            if j == i + 1 or np.all(y[i + 1 : j] < line - 1e-12):
                edges.append((i, j))
    return edges


def test_visibility_matches_bruteforce():
    rng = np.random.default_rng(3)
    t = np.arange(25.0)
    y = rng.normal(size=25)
    assert visibility_edges(t, y) == _bruteforce_edges(t, y)


def test_convex_curve_is_fully_visible():
    t = np.arange(15.0)
    y = t**2
    edges = visibility_edges(t, y)
    assert len(edges) == 15 * 14 // 2


def test_turning_points_on_sine():
    t = np.linspace(0.0, 10.0, 4000)
    y = np.sin(2.0 * np.pi * t)
    qc = quantify(t, y)
    assert 18 <= qc.signal_mask.sum() <= 22


def test_support_nodes_fill_gaps():
    rng = np.random.default_rng(0)
    t = np.concatenate([np.arange(11.0), [60.0]])
    y = rng.normal(size=t.size)
    qc = quantify(t, y)
    gaps = np.diff(qc.t)
    assert gaps.max() <= 6.0 + 1e-6


@pytest.mark.parametrize("regime", ["near", "far"])
def test_features_are_finite(regime):
    rng = np.random.default_rng(1)
    for label in range(4):
        curve = generate_curve(label, rng, regime)
        qc = quantify(curve.t, curve.y)
        values = summarize(qc)
        assert all(np.isfinite(v) for v in values.values()), (regime, label)
