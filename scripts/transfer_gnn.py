#!/usr/bin/env python3
"""Transfer the GNN from dense TESS light to sparse PLAsTiCC.

The GNN is data-hungry (it loses on 630 PLAsTiCC training objects) and TESS
provides dense graphs. This pretrains the hierarchical GNN on TESS full graphs,
then fine-tunes on the 900 PLAsTiCC objects, against an identical from-scratch
arm (same architecture, epochs, early stopping, seeds). The only difference is
the initial weights.

Usage:  uv run python scripts/transfer_gnn.py
"""

from __future__ import annotations

import csv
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

from quantification.gnn import BAND_FEATURES, HierarchicalGNN, band_graph, collate
from quantification.models import macro_f1
from quantification.multiband import curves_multiband
from quantification.plasticc import load_training

TARGETS = [90, 42, 16, 92, 88]
SEEDS = (0, 1, 2)
PRETRAIN_EPOCHS = 60
FINETUNE_EPOCHS = 60
PATIENCE = 15
BATCH = 16
N_MAX = 2000
MANIFEST = ROOT / "data/raw/tess/manifest.csv"


def _load_tess(path: Path):
    try:
        data = np.loadtxt(ROOT / path, delimiter=",", skiprows=1)
    except Exception:  # noqa: BLE001
        return None
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > N_MAX:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, N_MAX)).astype(int))
        t, y = t[idx], y[idx]
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], y[keep]


def _epoch(model, store, idx, y, opt, rng) -> float:
    model.train()
    order = rng.permutation(idx)
    losses = []
    for lo in range(0, order.size, BATCH):
        chunk = [int(v) for v in order[lo : lo + BATCH]]
        batch = collate(chunk, store)
        opt.zero_grad()
        logits, _ = model(batch)
        loss = F.cross_entropy(logits, torch.from_numpy(y)[chunk])
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def _predict(model, store, idx) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits, _ = model(collate([int(v) for v in idx], store))
    return logits.argmax(dim=1).numpy()


def pretrain() -> dict:
    with MANIFEST.open() as fh:
        rows = list(csv.DictReader(fh))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    kept = {c for c, n in counts.items() if n >= 6}
    rows = [r for r in rows if r["class"] in kept]
    classes = sorted(kept)
    label_of = {c: i for i, c in enumerate(classes)}
    store, labels = {}, []
    for i, r in enumerate(rows):
        loaded = _load_tess(Path(r["file"]))
        if loaded is None:
            continue
        t, y = loaded
        store[(len(labels), 0)] = band_graph(t, y)
        labels.append(label_of[r["class"]])
    y = np.asarray(labels)
    print(f"pretraining on {len(y)} TESS curves, {len(classes)} classes")

    torch.manual_seed(0)
    np.random.seed(0)
    model = HierarchicalGNN(band_feat_dim=BAND_FEATURES)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    for epoch in range(PRETRAIN_EPOCHS):
        loss = _epoch(model, store, np.arange(len(y)), y, opt, rng)
        if epoch % 15 == 0:
            acc = float(np.mean(_predict(model, store, np.arange(len(y))) == y))
            print(f"  pretrain epoch {epoch:2d} loss {loss:.3f} train acc {acc:.3f}")
    return model.state_dict()


def finetune(seed: int, curves, y: np.ndarray, tr: np.ndarray, te: np.ndarray, init) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    store = {}
    for i, c in enumerate(curves):
        for b, (t, yy) in c.bands.items():
            store[(i, b)] = band_graph(t, yy)
    tr_fit, tr_val = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=seed)
    model = HierarchicalGNN(band_feat_dim=BAND_FEATURES)
    if init is not None:
        state = {k: v for k, v in init.items() if not k.startswith("head.")}
        model.load_state_dict(state, strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FINETUNE_EPOCHS)
    rng = np.random.default_rng(seed + 11)
    best, best_state, bad = -1.0, None, 0
    for _ in range(FINETUNE_EPOCHS):
        _epoch(model, store, tr_fit, y, opt, rng)
        sched.step()
        val = macro_f1(y[tr_val], _predict(model, store, tr_val))
        if val > best + 1e-4:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"macro_f1": macro_f1(y[te], _predict(model, store, te)), "val_f1": best}


def main() -> None:
    t0 = time.perf_counter()
    pretrained = pretrain()
    torch.save(pretrained, ROOT / "results/gnn_pretrain.pt")

    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    arms: dict[str, list[float]] = {"scratch": [], "pretrained": []}
    for seed in SEEDS:
        curves = curves_multiband(
            lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
            window=150.0, seed=seed,
        )
        y = np.array([c.label for c in curves])
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        for arm, init in (("scratch", None), ("pretrained", pretrained)):
            r = finetune(seed, curves, y, tr, te, init)
            arms[arm].append(r["macro_f1"])
            print(f"seed {seed} [{arm}]: test {r['macro_f1']:.3f} (val {r['val_f1']:.3f})")

    report = {
        "pretrain": {"dataset": "TESS full graphs", "epochs": PRETRAIN_EPOCHS},
        "arms": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_seed": v}
            for k, v in arms.items()
        },
        "runtime_s": time.perf_counter() - t0,
    }
    (ROOT / "results/transfer_gnn.json").write_text(json.dumps(report, indent=2))
    for k, v in report["arms"].items():
        print(f"{k}: {v['mean']:.3f} ± {v['std']:.3f}")
    print(f"wrote {ROOT / 'results/transfer_gnn.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
