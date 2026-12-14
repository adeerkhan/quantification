"""A minimal JEPA for light-curve event sequences.

Joint-Embedding Predictive Architecture, reduced to what our data can support:
an online encoder reads a sequence of event tokens with a contiguous block
masked, a target encoder (EMA of the online one, stop-gradient) encodes the
unmasked sequence, and a small predictor maps the online context embeddings at
the masked positions to the target embeddings there. The loss is smooth-L1 in
latent space, so no flux value is ever reconstructed.

The point of the test: does self-supervised pretraining on unlabeled event
sequences (PLAsTiCC, TESS, Kepler) improve the downstream TESS classifier with
its 109 labelled curves?
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eventtransformer import EventBatch


def block_mask(batch: EventBatch, rng: np.random.Generator, ratio: float = 0.3) -> torch.Tensor:
    """Mask one contiguous block per sample, inside its true tokens."""
    lengths = batch.mask.sum(dim=1).cpu().numpy()
    masked = torch.zeros_like(batch.mask)
    for i, n in enumerate(lengths):
        n = int(n)
        if n < 3:
            continue
        k = max(1, int(round(ratio * n)))
        start = int(rng.integers(0, n - k + 1))
        masked[i, start : start + k] = True
    return masked & batch.mask


class JEPA(nn.Module):
    def __init__(self, encoder: nn.Module, dim: int = 64, ema: float = 0.996) -> None:
        super().__init__()
        self.online = encoder
        self.target = copy.deepcopy(encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )
        self.mask_token = nn.Parameter(torch.zeros(dim))
        self.ema = ema

    @torch.no_grad()
    def update_target(self) -> None:
        for po, pt in zip(self.online.parameters(), self.target.parameters()):
            pt.data.mul_(self.ema).add_(po.data, alpha=1.0 - self.ema)
        for bo, bt in zip(self.online.buffers(), self.target.buffers()):
            bt.data.copy_(bo.data)

    def loss(self, batch: EventBatch, masked: torch.Tensor) -> torch.Tensor:
        ctx = self.online(batch, masked, self.mask_token)
        with torch.no_grad():
            tgt = self.target(batch)
        pred = self.predictor(ctx[masked])
        true = tgt[masked]
        true = F.normalize(true, dim=-1)
        pred = F.normalize(pred, dim=-1)
        return F.smooth_l1_loss(pred, true)
