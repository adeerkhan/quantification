import numpy as np
import torch

from quantification.gnn import (
    BAND_FEATURES,
    EDGE_FEATURES,
    N_BAND,
    NODE_FEATURES,
    HierarchicalGNN,
    band_graph,
    collate,
)
from quantification.synth import generate_cohort


def _curve(seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 50, 40))
    return t, np.sin(t / 3) + 0.05 * rng.normal(size=t.size)


def test_band_graph_shapes():
    t, y = _curve()
    x, ei, ea, feat = band_graph(t, y)
    assert x.shape[1] == NODE_FEATURES
    assert ei.shape[0] == 2 and ea.shape[1] == EDGE_FEATURES
    assert ei.shape[1] == ea.shape[0]
    assert feat.shape == (BAND_FEATURES,)
    pairs = set(map(tuple, ei.T.tolist()))
    assert all((j, i) in pairs for i, j in pairs)  # bidirectional


def test_collate_offsets_and_mask():
    curves = generate_cohort(2, regime="near", seed=0)
    store = {(i, b): band_graph(c.t, c.y) for i, c in enumerate(curves) for b in (0, 2)}
    batch = collate([0, 1, 2], store)
    assert batch.present.shape == (3, N_BAND)
    assert batch.present[:, [0, 2]].all()
    assert not batch.present[:, [1, 3, 4, 5]].any()
    n = sum(store[(i, b)][0].shape[0] for i in range(3) for b in (0, 2))
    assert batch.x.shape[0] == n
    assert batch.node_obj.max().item() == 2


def test_gnn_forward_and_mask():
    torch.manual_seed(0)
    curves = generate_cohort(2, regime="near", seed=0)
    store = {(i, b): band_graph(c.t, c.y) for i, c in enumerate(curves) for b in range(6)}
    batch = collate(list(range(len(curves))), store)
    model = HierarchicalGNN().eval()
    logits, attn = model(batch)
    assert logits.shape == (len(curves), 5)
    assert attn.shape[0] == len(curves)

    store2 = {k: v for k, v in store.items() if k != (0, 1)}
    batch2 = collate(list(range(len(curves))), store2)
    with torch.no_grad():
        logits2, attn2 = model(batch2)
    # a removed band is fully masked as an attention key
    assert torch.allclose(attn2[0, :, :, 1], torch.zeros(()))
    # and it does not perturb the other objects
    assert torch.allclose(logits[1:], logits2[1:], atol=1e-6)
