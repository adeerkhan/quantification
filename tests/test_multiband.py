import numpy as np

from quantification.multiband import (
    BANDS,
    BLOCK,
    COLOR_OFFSET,
    COUNT_OFFSET,
    N_EXTRA,
    MultiCurve,
    band_feature_matrix,
    clean_points,
    mask_band,
    shapley_from_values,
    with_band_dropout,
)


def test_clean_points_keeps_trend_drops_spike():
    # a smooth monotone rise is real signal; one isolated spike is not
    y = np.array([1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0, 29.0])
    err = np.full(y.size, 0.5)
    keep = clean_points(y, err)
    assert keep.all()
    y_spike = y.copy()
    y_spike[4] = 500.0  # inject a catastrophic outlier
    keep = clean_points(y_spike, err)
    assert not keep[4]
    assert keep[[0, -1]].all()  # endpoints always kept


def _curve(label: int, bands: dict[int, tuple[np.ndarray, np.ndarray]]) -> MultiCurve:
    return MultiCurve(object_id=label, label=label, bands=bands)


def test_feature_matrix_masks_missing_bands():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 40, 60)
    curves = [
        _curve(0, {b: (t, np.sin(t / (b + 2))) for b in BANDS}),
        _curve(1, {0: (t, np.sin(t)), 2: (t, np.cos(t))}),
    ]
    x, qcs = band_feature_matrix(curves)
    assert x.shape == (2, len(BANDS) * BLOCK + N_EXTRA)
    assert np.isfinite(x[0, : len(BANDS) * BLOCK]).all()
    assert np.isfinite(x[1, 0:BLOCK]).all()
    assert np.isnan(x[1, BLOCK : 2 * BLOCK]).all()
    assert x[1, -2] == 2
    assert len(qcs) == 8


def test_color_features_are_brightness_invariant():
    t = np.linspace(0, 40, 60)
    base = {b: (t, (b + 1) * np.sin(t / (b + 2)) + 10.0) for b in BANDS}
    scaled = {b: (t, 3.0 * y) for b, (t, y) in base.items()}
    xb, _ = band_feature_matrix([_curve(0, base)])
    xs, _ = band_feature_matrix([_curve(0, scaled)])
    assert np.allclose(
        xb[0, COLOR_OFFSET:COUNT_OFFSET], xs[0, COLOR_OFFSET:COUNT_OFFSET], equal_nan=True
    )


def test_mask_band_removes_color_and_count():
    x = np.ones((4, len(BANDS) * BLOCK + N_EXTRA))
    mask_band(x, 2)
    assert np.isnan(x[:, 2 * BLOCK : 3 * BLOCK]).all()
    assert np.isnan(x[:, COUNT_OFFSET + 2]).all()
    assert np.isnan(x[:, COLOR_OFFSET + 1]).all()  # u-r involves r
    assert np.isfinite(x[:, COLOR_OFFSET + 0]).all()  # u-g survives


def test_dropout_creates_nan_rows():
    x = np.ones((50, len(BANDS) * BLOCK + N_EXTRA))
    y = np.zeros(50, dtype=int)
    xa, ya = with_band_dropout(x, y, np.random.default_rng(1), copies=2, p=0.5)
    assert xa.shape[0] == 150
    assert ya.shape[0] == 150
    assert np.isnan(xa).any()


def test_shapley_is_additive_for_additive_values():
    rng = np.random.default_rng(2)
    weights = rng.normal(size=6)
    values = np.zeros(1 << 6)
    for mask in range(1 << 6):
        values[mask] = sum(weights[b] for b in range(6) if mask & (1 << b))
    phi = shapley_from_values(values, 6)
    assert np.allclose(phi, weights)
    assert np.isclose(phi.sum(), values[-1] - values[0])
