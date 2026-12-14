import numpy as np
import torch

from quantification.eventtransformer import EventEncoder, collate, tokenize
from quantification.jepa import JEPA, block_mask


def _batch(n_curves: int = 4):
    rng = np.random.default_rng(0)
    tokens = []
    for _ in range(n_curves):
        t = np.sort(rng.uniform(0.0, 60.0, 300))
        y = 1.0 + 0.2 * np.sin(2.0 * np.pi * t / 6.0) + rng.normal(0.0, 0.02, t.size)
        tokens.append(tokenize(t, y))
    return collate(tokens)


def test_block_mask_is_contiguous_and_inside_real_tokens():
    batch = _batch()
    rng = np.random.default_rng(1)
    masked = block_mask(batch, rng, ratio=0.3)
    assert masked.shape == batch.mask.shape
    assert (~masked | batch.mask).all()  # never mask padding
    for row in masked:
        idx = torch.nonzero(row).squeeze(1)
        if idx.numel():
            assert int(idx[-1] - idx[0] + 1) == idx.numel()  # contiguous block


def test_jepa_loss_is_finite_and_target_does_not_grad():
    torch.manual_seed(0)
    batch = _batch()
    model = JEPA(EventEncoder(dim=32, n_layers=1, n_heads=2), dim=32)
    masked = block_mask(batch, np.random.default_rng(2))
    loss = model.loss(batch, masked)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.online.inp.weight.grad is not None
    assert all(p.grad is None for p in model.target.parameters())


def test_ema_update_moves_target_towards_online():
    torch.manual_seed(0)
    batch = _batch()
    model = JEPA(EventEncoder(dim=32, n_layers=1, n_heads=2), dim=32, ema=0.5)
    before = model.target.inp.weight.detach().clone()
    opt = torch.optim.SGD(model.online.parameters(), lr=0.5)
    model.online.inp.weight.data.add_(1.0)
    model.update_target()
    after = model.target.inp.weight.detach()
    assert not torch.allclose(before, after)
    assert torch.allclose(after, 0.5 * before + 0.5 * model.online.inp.weight.detach(), atol=1e-6)
