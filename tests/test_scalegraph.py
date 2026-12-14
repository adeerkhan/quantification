import numpy as np

from quantification.scalegraph import (
    SCALES_DAYS,
    build_scale_graph,
    scale_feature_names,
    scale_features,
)


def _curve(seed: int = 0, n: int = 1200, span: float = 60.0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, span, n))
    y = (
        1.0
        + 0.20 * np.sin(2.0 * np.pi * t / 5.0)
        + 0.06 * np.sin(2.0 * np.pi * t / 1.3)
        + rng.normal(0.0, 0.01, t.size)
    )
    return t, y


def test_graph_has_nodes_at_the_fine_scales():
    t, y = _curve()
    g = build_scale_graph(t, y)
    scales = set(np.unique(g.node_scale))
    assert {0, 1, 2}.issubset(scales)      # fine scales must resolve the signal
    assert scales.issubset(set(range(len(SCALES_DAYS))))
    assert g.n_nodes > 0
    assert len(g.visibility_edges()) > 0


def test_coarse_scales_have_fewer_noise_events():
    t, y = _curve()
    g = build_scale_graph(t, y)
    counts = [int((g.node_scale == s).sum()) for s in range(len(SCALES_DAYS))]
    # the coarsest scale cannot have more events than the unsmoothed one
    assert counts[-1] <= counts[0]
    # a 5-day signal is resolved at the fine scales
    assert all(c > 0 for c in counts[:3])


def test_persistence_links_go_to_the_next_scale_and_are_chain_lengths():
    t, y = _curve()
    g = build_scale_graph(t, y)
    links = g.persistence_edges()
    assert len(links) > 0
    for u, v, kind in links:
        assert kind == 1
        assert g.node_scale[v] == g.node_scale[u] + 1
        assert g.node_kind[v] == g.node_kind[u]
    # survival counts how many further scales the chain reaches
    assert g.node_persistence.max() >= 1
    assert g.node_persistence.max() <= len(SCALES_DAYS) - 1


def test_feature_vector_is_fixed_length():
    t, y = _curve()
    f = scale_features(t, y)
    assert len(f) == len(scale_feature_names())
    assert all(np.isfinite(f))


def test_sparse_curve_yields_finite_features():
    # a nearly empty band must not produce NaN features
    t = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 0.01, 0.0, 0.01])
    f = scale_features(t, y)
    assert all(np.isfinite(f))


def test_graph_is_invariant_to_flux_units():
    t, y = _curve()
    g1 = build_scale_graph(t, y)
    g2 = build_scale_graph(t, 1000.0 * y + 50.0)
    assert abs(g1.n_nodes - g2.n_nodes) <= 1
    assert np.allclose(scale_features(t, y), scale_features(t, 1000.0 * y + 50.0), atol=1e-6)
