import numpy as np

from quantification.earthshine import CLASSES, PLANETS, SPECTRA, simulate_planet


def test_simulate_planet_shapes():
    rng = np.random.default_rng(0)
    t, flux = simulate_planet("earth-like", rng)
    assert t.shape == (720,) and flux.shape == (720, 6)
    assert np.isfinite(flux).all()
    assert (flux > 0).all()


def test_content_leaves_a_colour_signature():
    rng = np.random.default_rng(1)
    _, veg = simulate_planet("vegetated", rng)
    _, ocean = simulate_planet("ocean world", rng)
    # vegetation has the red edge: i/z brighter relative to r than an ocean world
    assert (veg[:, 4].mean() / veg[:, 2].mean()) > (ocean[:, 4].mean() / ocean[:, 2].mean())


def test_mixtures_are_valid():
    for kind in CLASSES:
        assert abs(sum(PLANETS[kind].values()) - 1.0) < 1e-9
    assert all(len(v) == 6 for v in SPECTRA.values())
