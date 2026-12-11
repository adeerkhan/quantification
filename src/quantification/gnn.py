"""Hierarchical graph network over per-band turning-point visibility graphs.

The LYNX-ECG hierarchy moved to light:

1. inside a passband: GINE message passing over the band's own visibility edges,
2. across passbands: one token per band, masked multi-head attention over the
   bands an object actually has (a missing band is simply not a key),
3. head: an MLP on the attended band summary.

Band tokens also carry the band's identity embedding and its log median flux
(the colour that per-band normalization would otherwise destroy).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FEATURE_NAMES, summarize
from .multiband import BANDS
from .quantify import quantify

N_BAND = len(BANDS)
KINDS = ("peak", "trough", "endpoint", "support")
NODE_FEATURES = 11
EDGE_FEATURES = 4
BAND_FEATURES = len(FEATURE_NAMES)


def band_graph(
    t: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Node features, directed edge index and edge features for one band."""
    qc = quantify(t, y)
    n = qc.n_nodes
    span = float(qc.t.max() - qc.t.min()) + 1e-9
    kind_idx = np.array([KINDS.index(k) for k in qc.kind])
    onehot = np.eye(len(KINDS))[kind_idx]
    deg = np.zeros(n)
    for i, j in qc.edges:
        deg[i] += 1
        deg[j] += 1
    prom = qc.prominence / (qc.prominence.max() + 1e-9)
    log_med = np.log10(max(float(np.median(y)), 1e-6))
    x = np.c_[
        (qc.t - qc.t.min()) / span,
        qc.y,
        onehot,
        prom,
        qc.width / span,
        deg / max(deg.max(), 1.0),
        np.full(n, log_med),
        np.full(n, np.log10(max(t.size, 1))),
    ].astype(np.float32)

    edge_index, edge_attr = [], []
    for i, j in qc.edges:
        dt = (qc.t[j] - qc.t[i]) / span
        dy = float(qc.y[j] - qc.y[i])
        edge_index += [(i, j), (j, i)]
        edge_attr += [[dt, dy, abs(dy), 1.0], [dt, -dy, abs(dy), 1.0]]
    ei = np.asarray(edge_index, dtype=np.int64).T if edge_index else np.zeros((2, 0), np.int64)
    ea = np.asarray(edge_attr, dtype=np.float32) if edge_attr else np.zeros((0, EDGE_FEATURES), np.float32)
    feat = np.asarray(list(summarize(qc).values()), dtype=np.float32)
    return x, ei, ea, feat


@dataclass
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    node_obj: torch.Tensor
    node_band: torch.Tensor
    present: torch.Tensor  # (B, N_BAND) bool
    band_feat: torch.Tensor  # (B, N_BAND, BAND_FEATURES), zero where absent

    def to(self, device: torch.device | str) -> "GraphBatch":
        return GraphBatch(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            node_obj=self.node_obj.to(device),
            node_band=self.node_band.to(device),
            present=self.present.to(device),
            band_feat=self.band_feat.to(device),
        )


def collate(
    indices: list[int],
    store: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    band_drop: float = 0.0,
    rng: np.random.Generator | None = None,
) -> GraphBatch:
    xs, eis, eas, nob, nba = [], [], [], [], []
    present = np.zeros((len(indices), N_BAND), dtype=bool)
    band_feat = np.zeros((len(indices), N_BAND, BAND_FEATURES), dtype=np.float32)
    node_off = 0
    for row, oi in enumerate(indices):
        bands = [b for b in range(N_BAND) if (oi, b) in store]
        if band_drop and rng is not None and len(bands) > 1:
            kept = [b for b in bands if rng.random() >= band_drop]
            bands = kept or [int(rng.choice(bands))]
        for b in bands:
            x, ei, ea, feat = store[(oi, b)]
            xs.append(x)
            nob.append(np.full(len(x), row, dtype=np.int64))
            nba.append(np.full(len(x), b, dtype=np.int64))
            if ei.size:
                eis.append(ei + node_off)
                eas.append(ea)
            present[row, b] = True
            band_feat[row, b] = feat
            node_off += len(x)
    return GraphBatch(
        x=torch.from_numpy(np.concatenate(xs)),
        edge_index=torch.from_numpy(np.concatenate(eis, axis=1) if eis else np.zeros((2, 0), np.int64)),
        edge_attr=torch.from_numpy(np.concatenate(eas) if eas else np.zeros((0, EDGE_FEATURES), np.float32)),
        node_obj=torch.from_numpy(np.concatenate(nob)),
        node_band=torch.from_numpy(np.concatenate(nba)),
        present=torch.from_numpy(present),
        band_feat=torch.from_numpy(band_feat),
    )


class GINELayer(nn.Module):
    """GINE: h_i' = MLP((1 + eps) h_i + sum_j ReLU(h_j + e_ji))."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(hidden + edge_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.eps = nn.Parameter(torch.zeros(1))
        self.upd = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        if src.numel():
            msg = self.msg(torch.cat([h[src], edge_attr], dim=1))
            agg = torch.zeros_like(h).index_add_(0, dst, msg)
        else:
            agg = torch.zeros_like(h)
        out = self.upd((1.0 + self.eps) * h + agg)
        return self.norm(h + self.drop(out))


class HierarchicalGNN(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        n_classes: int = 5,
        dropout: float = 0.2,
        node_dim: int = NODE_FEATURES,
        edge_dim: int = EDGE_FEATURES,
        band_feat_dim: int = 0,
        regression: bool = False,
    ) -> None:
        super().__init__()
        self.regression = regression
        self.node_in = nn.Linear(node_dim, hidden)
        self.gine = nn.ModuleList(
            [GINELayer(hidden, edge_dim, dropout) for _ in range(n_layers)]
        )
        self.band_pos = nn.Parameter(torch.zeros(N_BAND, hidden))
        self.band_feat_in = nn.Linear(band_feat_dim, hidden) if band_feat_dim else None
        self.attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, batch: GraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
        b = batch.present.shape[0]
        h = self.node_in(batch.x)
        for layer in self.gine:
            h = layer(h, batch.edge_index, batch.edge_attr)

        key = batch.node_obj * N_BAND + batch.node_band
        tok = h.new_zeros(b * N_BAND, h.shape[1]).index_add_(0, key, h)
        cnt = h.new_zeros(b * N_BAND).index_add_(0, key, torch.ones(h.shape[0], device=h.device))
        tok = (tok / cnt.clamp(min=1.0).unsqueeze(-1)).view(b, N_BAND, -1) + self.band_pos
        if self.band_feat_in is not None:
            tok = tok + self.band_feat_in(batch.band_feat)

        seq = tok.permute(1, 0, 2)  # (N_BAND, B, H)
        mask = ~batch.present  # True = ignore
        attn_out, attn_w = self.attn(
            seq, seq, seq, key_padding_mask=mask, need_weights=True, average_attn_weights=False
        )
        w = batch.present.float().unsqueeze(-1)
        summary = (attn_out.permute(1, 0, 2) * w).sum(1) / w.sum(1).clamp(min=1.0)
        return self.head(self.norm(summary)), attn_w
