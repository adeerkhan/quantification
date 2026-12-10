#!/usr/bin/env python3
"""GNN capacity check on dense synthetic curves.

If the hierarchical GNN cannot approach the event-feature model on 720 dense
synthetic curves, the PLAsTiCC gap is an architecture/training problem, not a
data-scale one. Same graphs for both: turning-point selection at a budget.

Usage:  uv run python scripts/train_gnn_synth.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

from quantification.gnn import BAND_FEATURES, HierarchicalGNN, band_graph, collate
from quantification.models import macro_f1
from quantification.selection import select
from quantification.synth import CLASSES, generate_cohort

BUDGETS = (40, 160)
SEEDS = (0, 1)
N_PER_CLASS = 180
EPOCHS = 60


def _fit_predict(store, tr, te, y, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HierarchicalGNN(hidden=48, n_layers=2, n_heads=4, band_feat_dim=BAND_FEATURES)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = torch.from_numpy(y)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(tr)
        for lo in range(0, order.size, 16):
            idx = [int(v) for v in order[lo : lo + 16]]
            batch = collate(idx, store)
            opt.zero_grad()
            logits, _ = model(batch)
            F.cross_entropy(logits, yt[idx]).backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        logits, _ = model(collate([int(v) for v in te], store))
    return logits.argmax(dim=1).numpy()


def main() -> None:
    t0 = time.perf_counter()
    curves = generate_cohort(N_PER_CLASS, regime="near", seed=0)
    y = np.array([c.label for c in curves])
    report: dict = {"classes": list(CLASSES), "n": len(curves), "budgets": list(BUDGETS), "gnn": {}}
    for k in BUDGETS:
        store = {}
        for i, c in enumerate(curves):
            idx = select(c.t, c.y, k, "turning")
            store[(i, 0)] = band_graph(c.t[idx], c.y[idx])
        scores = []
        for seed in SEEDS:
            cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
            for tr, te in cv.split(np.zeros(len(y)), y):
                scores.append(macro_f1(y[te], _fit_predict(store, tr, te, y, seed)))
        report["gnn"][str(k)] = {"mean": float(np.mean(scores)), "std": float(np.std(scores))}
        print(f"budget {k:3d}: GNN {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/gnn_synth.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {ROOT / 'results/gnn_synth.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
