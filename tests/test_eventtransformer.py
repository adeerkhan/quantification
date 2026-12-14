import numpy as np
import torch

from quantification.eventtransformer import (
    TOKEN_FEATURES,
    EventTransformer,
    collate,
    tokenize,
)


def _curve(seed: int = 0, alpha: float = 1.0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 80.0, 900)) * alpha
    y = 1.0 + 0.3 * np.sin(2.0 * np.pi * t / (5.0 * alpha)) + rng.normal(0.0, 0.02, t.size)
    return t, y


def test_tokenize_shapes_and_finiteness():
    t, y = _curve()
    x, times = tokenize(t, y)
    assert x.shape[1] == TOKEN_FEATURES
    assert x.shape[0] == times.size
    assert np.isfinite(x).all() and np.isfinite(times).all()


def test_tokens_are_time_dilation_invariant():
    t, y = _curve()
    x1, tt1 = tokenize(t, y)
    x2, tt2 = tokenize(2.0 * t, y)
    assert x1.shape == x2.shape
    assert np.allclose(x1, x2, atol=1e-4)
    assert np.allclose(tt1, tt2, atol=1e-4)  # times are in median-gap units


def test_model_is_permutation_invariant():
    torch.manual_seed(0)
    t, y = _curve()
    x, times = tokenize(t, y)
    model = EventTransformer(dim=32, n_layers=1, n_heads=4).eval()
    b1 = collate([(x, times)])
    perm = np.random.default_rng(1).permutation(x.shape[0])
    b2 = collate([(x[perm], times[perm])])
    with torch.no_grad():
        o1 = model(b1)
        o2 = model(b2)
    assert o1.shape == (1, 4)
    assert torch.allclose(o1, o2, atol=1e-4)


def test_padding_masks_do_not_change_a_short_curve():
    torch.manual_seed(0)
    t, y = _curve()
    x, times = tokenize(t, y)
    n = min(6, x.shape[0])
    model = EventTransformer(dim=32, n_layers=1, n_heads=2).eval()
    solo = collate([(x[:n], times[:n])])
    padded = collate([(x[:n], times[:n]), (x, times)])
    with torch.no_grad():
        a = model(solo)[0]
        b = model(padded)[0]
    assert torch.allclose(a, b, atol=1e-4)
