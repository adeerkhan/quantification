#!/usr/bin/env python3
"""Event-token transformer on dense TESS, against the feature baseline.

Same 109 curves, four classes and grouped-by-star folds as
``scalegraph_tess.py`` (single-scale events: 0.903). This is the fair test of
whether reading the event sequence directly beats summarising it.

Usage:  uv run python scripts/train_event_transformer.py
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

from quantification.eventtransformer import EventTransformer, collate, tokenize
from quantification.models import macro_f1

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 2000
EPOCHS = 60
BATCH = 16
SEEDS = (0, 1, 2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load(path: Path):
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
    t, y = t[keep], y[keep]
    return (t, y) if t.size > 64 else None


def _train_fold(tokens, y, tr, te, n_out: int, seed: int) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EventTransformer(dim=64, n_layers=2, n_heads=4, n_out=n_out).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = torch.from_numpy(y).to(DEVICE)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(tr)
        for lo in range(0, order.size, BATCH):
            chunk = [int(v) for v in order[lo : lo + BATCH]]
            batch = collate([tokens[i] for i in chunk]).to(DEVICE)
            opt.zero_grad()
            logits = model(batch)
            F.cross_entropy(logits, yt[chunk]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        logits = model(collate([tokens[i] for i in te]).to(DEVICE))
    return macro_f1(y[te], logits.argmax(1).cpu().numpy())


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

    tokens, y, groups = [], [], []
    for r in rows:
        loaded = _load(Path(r["file"]))
        if loaded is None:
            continue
        t, yy = loaded
        tokens.append(tokenize(t, yy))
        y.append(label_of[r["class"]])
        groups.append(r["name"])
    y = np.array(y)
    groups = np.array(groups)
    n_out = len(classes)
    print(f"{len(y)} curves, {len(set(groups))} stars, classes {classes}, device {DEVICE}")

    n_splits = max(2, min(4, len(set(groups)), int(np.bincount(y).min())))
    scores = []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, te in cv.split(np.zeros(len(y)), y, groups):
            scores.append(_train_fold(tokens, y, tr, te, n_out, seed))
        print(f"seed {seed}: {np.mean(scores):.3f} ({time.perf_counter() - t0:.0f}s)", flush=True)

    report = {
        "n_curves": int(len(y)),
        "n_stars": int(len(set(groups))),
        "classes": classes,
        "device": str(DEVICE),
        "macro_f1": {"mean": float(np.mean(scores)), "std": float(np.std(scores))},
        "reference_single_scale_events": 0.903,
        "runtime_s": time.perf_counter() - t0,
    }
    (ROOT / "results/event_transformer_tess.json").write_text(json.dumps(report, indent=2))
    print(f"event transformer: {report['macro_f1']['mean']:.3f} ± {report['macro_f1']['std']:.3f} "
          f"(single-scale events 0.903)")
    print(f"wrote {ROOT / 'results/event_transformer_tess.json'}")


if __name__ == "__main__":
    main()
