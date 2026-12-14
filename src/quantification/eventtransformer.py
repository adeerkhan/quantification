"""Light curves as sequences of events, read by a relative-time transformer.

Each turning point becomes a token: kind, relative amplitude, prominence, width,
and the log gap to the previous event. Attention is biased by the *log time
separation* between tokens, so the model sees relative timing (invariant to time
dilation and sampling) rather than absolute position. Mean pooling over tokens
makes the output invariant to arbitrary node ordering, and the head can be a
classifier or a distribution over a continuous target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .quantify import quantify

KINDS = ("peak", "trough", "endpoint", "support")
N_KIND = len(KINDS)
TOKEN_FEATURES = N_KIND + 5
N_TIME_BUCKETS = 24


def tokenize(
    t: np.ndarray, y: np.ndarray, n_harmonics_unused: None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Event tokens and their times. Significant extrema only."""
    qc = quantify(t, y)
    kinds = np.asarray(qc.kind)
    sig = np.isin(kinds, ("peak", "trough"))
    if sig.sum() < 2:
        sig = np.ones_like(kinds, dtype=bool)
    idx = np.nonzero(sig)[0]
    et = qc.t[idx]
    ey = qc.y[idx]
    ek = np.array([KINDS.index(kinds[i]) for i in idx])
    ep = qc.prominence[idx]
    ew = qc.width[idx]

    span = float(qc.t.max() - qc.t.min()) + 1e-9
    amp = float(np.ptp(qc.y)) + 1e-9
    dt = np.diff(et)
    med_dt = float(np.median(dt)) if dt.size else span
    gaps = np.concatenate([[med_dt], dt]) / med_dt

    onehot = np.eye(N_KIND)[ek]
    x = np.c_[
        onehot,
        (ey - ey.mean()) / amp,
        ep / (ep.max() + 1e-9),
        np.clip(ew / span, 0.0, 1.0),
        np.log1p(np.clip(gaps, 0.0, 1e6)),
        (et - et.mean()) / span,
    ].astype(np.float32)
    return x, (et / med_dt).astype(np.float32)  # times in units of the median gap


def time_bucket(dt: np.ndarray) -> np.ndarray:
    """Log-spaced buckets of relative time separation."""
    b = np.floor(np.log2(np.clip(dt, 1e-6, None)) + 8.0).astype(int)
    return np.clip(b, 0, N_TIME_BUCKETS - 1)


@dataclass
class EventBatch:
    x: torch.Tensor          # (B, N, F)
    times: torch.Tensor      # (B, N)
    mask: torch.Tensor       # (B, N) bool, True = real token

    def to(self, device: torch.device | str) -> "EventBatch":
        return EventBatch(self.x.to(device), self.times.to(device), self.mask.to(device))


def collate(tokens: list[tuple[np.ndarray, np.ndarray]]) -> EventBatch:
    n_max = max(x.shape[0] for x, _ in tokens)
    b = len(tokens)
    x = torch.zeros(b, n_max, TOKEN_FEATURES)
    times = torch.zeros(b, n_max)
    mask = torch.zeros(b, n_max, dtype=torch.bool)
    for i, (xi, ti) in enumerate(tokens):
        n = xi.shape[0]
        x[i, :n] = torch.from_numpy(xi)
        times[i, :n] = torch.from_numpy(ti)
        mask[i, :n] = True
    return EventBatch(x, times, mask)


class RelativeTimeAttention(nn.Module):
    """Multi-head attention whose logits are biased by log time separation."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.h = n_heads
        self.d = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.bias = nn.Parameter(torch.zeros(n_heads, N_TIME_BUCKETS))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, times: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, dim = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, d)
        logits = (q @ k.transpose(-2, -1)) / (self.d**0.5)

        dt = (times[:, :, None] - times[:, None, :]).abs()
        buckets = time_bucket(dt.cpu().numpy())
        bias = self.bias[:, torch.from_numpy(buckets).to(x.device)]  # (H, B, N, N)
        logits = logits + bias.permute(1, 0, 2, 3)

        logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))
        att = self.drop(torch.softmax(logits, dim=-1))
        out = att @ v
        out = out.permute(0, 2, 1, 3).reshape(b, n, dim)
        return self.proj(out)


class EventBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.att = RelativeTimeAttention(dim, n_heads, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, times, mask):
        x = self.norm1(x + self.drop(self.att(x, times, mask)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class EventEncoder(nn.Module):
    """Token encoder shared by the supervised model and the JEPA pretrainer."""

    def __init__(self, dim: int = 64, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(TOKEN_FEATURES, dim)
        self.blocks = nn.ModuleList([EventBlock(dim, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, batch, masked: torch.Tensor | None = None,
                mask_token: torch.Tensor | None = None) -> torch.Tensor:
        x = self.inp(batch.x)
        if masked is not None and mask_token is not None:
            x = x + masked.unsqueeze(-1).float() * mask_token
        for block in self.blocks:
            x = block(x, batch.times, batch.mask)
        return self.norm(x)


class EventTransformer(nn.Module):
    """Transformer over event tokens with relative-time attention bias."""

    def __init__(
        self,
        dim: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        n_out: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = EventEncoder(dim, n_layers, n_heads, dropout)
        self.head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, n_out)
        )
        self.n_out = n_out

    def forward(self, batch: EventBatch) -> torch.Tensor:
        x = self.encoder(batch)
        w = batch.mask.float().unsqueeze(-1)
        pooled = (x * w).sum(1) / w.sum(1).clamp(min=1.0)
        return self.head(pooled)
