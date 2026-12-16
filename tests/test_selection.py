import numpy as np

from quantification.multiband import MultiCurve
from quantification.selection import (
    HVG_BLOCK,
    degree_select,
    hybrid_select,
    hvg_descriptors,
    hvg_feature_matrix,
    phase_select,
    resample_curves,
    turning_select,
    uniform_select,
)


def _curve():
    rng = np.random.default_rng(0)
    t = np.arange(20, dtype=float)
    y = np.sin(t / 3) + 0.05 * rng.normal(size=t.size)
    return t, y


def test_uniform_select_budget():
    t, y = _curve()
    idx = uniform_select(t, y, 6)
    assert idx.size == 6
    assert idx[0] == 0 and idx[-1] == t.size - 1
    assert np.all(np.diff(idx) > 0)


def test_degree_select_picks_hub():
    # a dominant central spike is visible from every point: highest degree
    t = np.arange(11, dtype=float)
    y = np.zeros(11)
    y[5] = 10.0
    assert degree_select(t, y, 1).tolist() == [5]


def test_turning_select_endpoints_and_cap():
    t, y = _curve()
    idx = turning_select(t, y, 5)
    assert idx.size <= 5
    assert idx.min() == 0 and idx.max() == t.size - 1
    assert turning_select(t, y, 3).size >= 3


def test_hybrid_mixes_both_ends():
    rng = np.random.default_rng(3)
    t = np.arange(200, dtype=float)
    y = np.sin(t / 5.0) + 0.05 * rng.normal(size=t.size)
    idx = hybrid_select(t, y, 20)
    assert idx.size <= 20
    gaps = np.diff(idx)
    assert gaps.max() <= 20  # even fill covers the span, not just extrema
    assert idx[0] == 0 and idx[-1] == t.size - 1


def test_phase_select_covers_every_orbital_bin():
    rng = np.random.default_rng(4)
    t = np.arange(200, dtype=float)
    y = np.sin(2 * np.pi * t / 10) + 0.02 * rng.normal(size=t.size)
    idx = phase_select(t, y, 10, 10.0)
    assert idx.size == 10
    phase = np.mod(t[idx] - t[0], 10.0) / 10.0
    assert len(np.unique((phase * 10).astype(int))) == 10


def test_hvg_descriptors_shape():
    t, y = _curve()
    assert len(hvg_descriptors(t, y)) == HVG_BLOCK
    x = hvg_feature_matrix([MultiCurve(0, 0, {0: (t, y), 2: (t, y)})])
    assert x.shape == (1, 6 * HVG_BLOCK)
    assert np.isnan(x[0, HVG_BLOCK : 2 * HVG_BLOCK]).all()


def test_resample_curves_keeps_every_band_under_cap():
    rng = np.random.default_rng(1)
    t = np.arange(30, dtype=float)
    bands = {
        b: (t, np.sin(t / (b + 2)) + 0.02 * rng.normal(size=t.size)) for b in (0, 1, 2)
    }
    out = resample_curves([MultiCurve(0, 0, bands)], 6, "turning")
    assert len(out) == 1
    assert set(out[0].bands) == {0, 1, 2}
    assert all(tb.size <= 6 for tb, _ in out[0].bands.values())
