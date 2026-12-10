#!/usr/bin/env python3
"""GNN vs event features on dense real TESS graphs at matched node budgets.

The literature disagrees on whether visibility-graph descriptors or learned
graph representations are the better use of the same graphs (S5 vs S7). This
runs both on identical turning-point graphs: a hierarchical GNN (GINE + band
attention, single TESS channel) against the event-feature GBDT from
``gate_tess.py`` at the same per-curve node caps.

Usage:  uv run python scripts/train_gnn_tess.py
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
from sklearn.model_selection import StratifiedGroupKFold

from quantification.gnn import BAND_FEATURES, HierarchicalGNN, band_graph, collate
from quantification.models import macro_f1
from quantification.selection import select

BUDGETS = (40, 160, 320, 0)  # 0 = the full graph
SEEDS = (0, 1, 2)
N_MAX = 2000
EPOCHS = 50
MANIFEST = ROOT / "data/raw/tess/manifest.csv"


def _load(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        data = np.loadtxt(ROOT / path, delimiter=",", skiprows=1)
    except Exception:  # noqa: BLE001 - one bad file must not kill the run
        print(f"  skipping unreadable {path}")
        return None
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > N_MAX:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, N_MAX)).astype(int))
        t, y = t[idx], y[idx]
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], y[keep]


def _fit_predict(store, tr, te, y, seed: int, hybrid: bool) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HierarchicalGNN(
        hidden=48, n_layers=2, n_heads=4, band_feat_dim=BAND_FEATURES if hybrid else 0
    )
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
    batch = collate([int(v) for v in te], store)
    with torch.no_grad():
        logits, _ = model(batch)
    return logits.argmax(dim=1).numpy()


def main() -> None:
    t0 = time.perf_counter()
    with MANIFEST.open() as fh:
        rows = list(csv.DictReader(fh))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    kept = {c for c, n in counts.items() if n >= 6}
    rows = [r for r in rows if r["class"] in kept]
    classes = sorted(kept)
    label_of = {c: i for i, c in enumerate(classes)}
    curves = []
    for r in rows:
        loaded = _load(Path(r["file"]))
        if loaded is None:
            continue
        t, y = loaded
        curves.append((r["name"], label_of[r["class"]], t, y))
    y = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    print(f"{len(curves)} curves, {len(set(groups))} stars, classes {classes}")

    feature_ref = {}
    if (ROOT / "results/tess_gate.json").exists():
        feature_ref = json.loads((ROOT / "results/tess_gate.json").read_text())["macro_f1"]

    report: dict = {
        "classes": classes,
        "n_curves": len(curves),
        "n_stars": len(set(groups)),
        "budgets": list(BUDGETS),
        "gnn": {},
    }
    min_class = int(np.bincount(y).min())
    n_splits = max(2, min(4, len(set(groups)), min_class))

    for k in BUDGETS:
        store = {}
        for i, (_, _, t, yy) in enumerate(curves):
            idx = select(t, yy, k, "turning") if k else np.arange(t.size)
            store[(i, 0)] = band_graph(t[idx], yy[idx])
        scores = []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr, te in cv.split(np.zeros(len(y)), y, groups):
                pred = _fit_predict(store, tr, te, y, seed, hybrid=True)
                scores.append(macro_f1(y[te], pred))
        report["gnn"][str(k)] = {"mean": float(np.mean(scores)), "std": float(np.std(scores))}
        feat = feature_ref.get(str(k), {}).get("turning", {}).get("mean")
        print(
            f"budget {k:3d}: GNN {np.mean(scores):.3f} ± {np.std(scores):.3f}"
            + (f" | feature GBDT {feat:.3f}" if feat is not None else "")
        )

    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/gnn_tess.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {ROOT / 'results/gnn_tess.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
