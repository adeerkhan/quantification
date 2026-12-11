#!/usr/bin/env python3
"""Earth-light at full density: GNN vs hand features on the GPU.

The simulator gives unlimited labelled data, so this is the regime where a
graph network can actually be trained hard: every object is six full band
graphs (720 samples each), not a truncated budget. Two tasks:

* content    - which planet class (5 mixtures),
* patchiness - well-mixed vs clustered surface at fixed mean colour (3 levels).

The feature baseline sees the same full curves, so the comparison is like for
like. Runs on the GPU when available.

Usage:  uv run python scripts/earthlight_gnn.py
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
from sklearn.model_selection import train_test_split

from quantification.earthshine import CLASSES, simulate_planet
from quantification.gnn import BAND_FEATURES, HierarchicalGNN, band_graph, collate
from quantification.models import macro_f1
from quantification.multiband import MultiCurve, band_feature_matrix

N_PER_CLASS = 300
SEEDS = (0, 1, 2)
EPOCHS = 80
BATCH = 16
PATCH_LEVELS = (0.0, 0.5, 1.0)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_content(seed: int) -> tuple[list[MultiCurve], np.ndarray]:
    rng = np.random.default_rng(seed)
    curves = []
    for label, kind in enumerate(CLASSES):
        for _ in range(N_PER_CLASS):
            t, flux = simulate_planet(kind, rng)
            curves.append(
                MultiCurve(len(curves), label, {b: (t, flux[:, b]) for b in range(flux.shape[1])})
            )
    order = rng.permutation(len(curves))
    return [curves[i] for i in order], np.array([curves[i].label for i in order])


def build_patchiness(seed: int) -> tuple[list[MultiCurve], np.ndarray]:
    rng = np.random.default_rng(seed)
    curves = []
    for label, level in enumerate(PATCH_LEVELS):
        for _ in range(N_PER_CLASS):
            t, flux = simulate_planet("earth-like", rng, patchiness=level)
            curves.append(
                MultiCurve(len(curves), label, {b: (t, flux[:, b]) for b in range(flux.shape[1])})
            )
    order = rng.permutation(len(curves))
    return [curves[i] for i in order], np.array([curves[i].label for i in order])


def _store(curves, budget: int | None) -> dict:
    store = {}
    for i, c in enumerate(curves):
        for b, (t, y) in c.bands.items():
            if budget is not None:
                idx = np.unique(np.round(np.linspace(0, t.size - 1, budget)).astype(int))
                t, y = t[idx], y[idx]
            store[(i, b)] = band_graph(t, y)
    return store


def train_gnn(store, y, tr, te, n_classes: int, seed: int) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HierarchicalGNN(hidden=64, n_layers=3, n_heads=4, n_classes=n_classes,
                            band_feat_dim=BAND_FEATURES).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = torch.from_numpy(y).to(DEVICE)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(tr)
        for lo in range(0, order.size, BATCH):
            chunk = [int(v) for v in order[lo : lo + BATCH]]
            batch = collate(chunk, store).to(DEVICE)
            opt.zero_grad()
            logits, _ = model(batch)
            F.cross_entropy(logits, yt[chunk]).backward()
            opt.step()
        sched.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for lo in range(0, te.size, 64):
            chunk = [int(v) for v in te[lo : lo + 64]]
            logits, _ = model(collate(chunk, store).to(DEVICE))
            preds.append(logits.argmax(1).cpu().numpy())
    return macro_f1(y[te], np.concatenate(preds))


def run_task(name: str, builder, n_classes: int) -> dict:
    t0 = time.perf_counter()
    gnn_scores, feat_scores = [], []
    for seed in SEEDS:
        curves, y = builder(seed)
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        store = _store(curves, None)
        gnn_scores.append(train_gnn(store, y, tr, te, n_classes, seed))

        x, _ = band_feature_matrix(curves)
        rf_scores = []
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
        rf.fit(x[tr], y[tr])
        feat_scores.append(macro_f1(y[te], rf.predict(x[te])))
        print(
            f"[{name}] seed {seed}: GNN {gnn_scores[-1]:.3f} | features {feat_scores[-1]:.3f} "
            f"({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    return {
        "n": int(len(curves)),
        "classes": n_classes,
        "gnn": {"mean": float(np.mean(gnn_scores)), "std": float(np.std(gnn_scores)), "per_seed": gnn_scores},
        "features": {"mean": float(np.mean(feat_scores)), "std": float(np.std(feat_scores)), "per_seed": feat_scores},
        "chance": 1.0 / n_classes,
    }


def main() -> None:
    print(f"device: {DEVICE}", flush=True)
    report = {
        "device": str(DEVICE),
        "seeds": list(SEEDS),
        "n_per_class": N_PER_CLASS,
        "epochs": EPOCHS,
        "content": run_task("content", build_content, len(CLASSES)),
        "patchiness": run_task("patchiness", build_patchiness, len(PATCH_LEVELS)),
    }
    (ROOT / "results/earthlight_gnn.json").write_text(json.dumps(report, indent=2))
    for task in ("content", "patchiness"):
        r = report[task]
        print(
            f"{task}: GNN {r['gnn']['mean']:.3f}±{r['gnn']['std']:.3f} | "
            f"features {r['features']['mean']:.3f}±{r['features']['std']:.3f} | "
            f"chance {r['chance']:.2f}"
        )
    print(f"wrote {ROOT / 'results/earthlight_gnn.json'}")


if __name__ == "__main__":
    main()
