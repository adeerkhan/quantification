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


def test_cloud_cover_adds_day_to_day_variability():
    # geometry is drawn before cloud randomness, so with one seed the two runs
    # describe the same planet and differ only by cloud cover
    kw = dict(n_patches=200, n_steps=480, days=20.0, period=3.0, noise=0.0)
    _, clear = simulate_planet("earth-like", np.random.default_rng(7), **kw)
    _, cloudy = simulate_planet(
        "earth-like", np.random.default_rng(7), cloud_cover=0.3, **kw
    )
    residual = cloudy - clear
    day = np.floor(np.linspace(0.0, 20.0, 480)).astype(int)
    day_means = np.array([residual[day == d].mean(axis=0) for d in np.unique(day)])

    assert np.std(residual) > 1e-3            # clouds change the light
    assert np.std(day_means) > 1e-3           # and differently from day to day
    assert (cloudy > 0).all()
