#!/usr/bin/env python3
"""Does JEPA pretraining help the event-token transformer on TESS?

Pretrain the event encoder with a JEPA objective on unlabeled event sequences
(PLAsTiCC bands + TESS + Kepler), then fine-tune on the 109 labelled TESS curves
with the same probability grouped folds as the supervised run, and compare with
the supervised transformer (seed 0: 0.814) and single-scale features (0.903).

Usage:  uv run python scripts/jepa_tess.py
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

from quantification.eventtransformer import (
    EventEncoder,
    EventTransformer,
    collate,
    tokenize,
)
from quantification.jepa import JEPA, block_mask
from quantification.models import macro_f1
from quantification.multiband import curves_multiband
from quantification.plasticc import load_training

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRETRAIN_SEQS = 2500
PRETRAIN_EPOCHS = 15
FINETUNE_EPOCHS = 60
BATCH = 32
N_MAX = 2000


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


def _tess_supervised_set():
    rows = list(csv.DictReader((ROOT / "data/raw/tess/manifest.csv").open()))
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
        tokens.append(tokenize(*loaded))
        y.append(label_of[r["class"]])
        groups.append(r["name"])
    return tokens, np.array(y), np.array(groups), classes


def _unlabeled_corpus():
    seqs = []
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    curves = curves_multiband(
        lc, meta, [90, 42, 16, 92, 88], n_per_class=150, min_bands=3, min_points=3,
        window=150.0, seed=0,
    )
    for c in curves:
        for t, yy in c.bands.values():
            if t.size >= 5:
                seqs.append(tokenize(t, yy))
    for name in ("tess", "kepler"):
        man = ROOT / f"data/raw/{name}/manifest.csv"
        if not man.exists():
            continue
        for r in csv.DictReader(man.open()):
            loaded = _load(Path(r["file"]))
            if loaded:
                seqs.append(tokenize(*loaded))
    return seqs[:PRETRAIN_SEQS]


def pretrain(seqs) -> EventEncoder:
    torch.manual_seed(0)
    np.random.seed(0)
    rng = np.random.default_rng(0)
    encoder = EventEncoder(dim=64, n_layers=2, n_heads=4)
    model = JEPA(encoder, dim=64).to(DEVICE)
    opt = torch.optim.AdamW(
        list(model.online.parameters()) + list(model.predictor.parameters()),
        lr=5e-4, weight_decay=1e-2,
    )
    t0 = time.perf_counter()
    for epoch in range(PRETRAIN_EPOCHS):
        model.train()
        order = rng.permutation(len(seqs))
        losses = []
        for lo in range(0, order.size, BATCH):
            chunk = [seqs[i] for i in order[lo : lo + BATCH]]
            if len(chunk) < 2:
                continue
            batch = collate(chunk).to(DEVICE)
            masked = block_mask(batch, rng).to(DEVICE)
            if masked.sum() == 0:
                continue
            opt.zero_grad()
            loss = model.loss(batch, masked)
            loss.backward()
            opt.step()
            model.update_target()
            losses.append(float(loss.detach()))
        if epoch % 5 == 0 or epoch == PRETRAIN_EPOCHS - 1:
            print(f"  pretrain epoch {epoch:2d} loss {np.mean(losses):.3f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    return model.online


def finetune_fold(tokens, y, tr, te, n_out: int, seed: int, pretrained) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EventTransformer(dim=64, n_layers=2, n_heads=4, n_out=n_out).to(DEVICE)
    if pretrained is not None:
        model.encoder.load_state_dict(pretrained.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FINETUNE_EPOCHS)
    yt = torch.from_numpy(y).to(DEVICE)
    rng = np.random.default_rng(seed)
    for _ in range(FINETUNE_EPOCHS):
        model.train()
        order = rng.permutation(tr)
        for lo in range(0, order.size, 16):
            chunk = [int(v) for v in order[lo : lo + 16]]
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
    tokens, y, groups, classes = _tess_supervised_set()
    seqs = _unlabeled_corpus()
    print(f"unlabeled sequences {len(seqs)} | TESS labelled {len(y)} | device {DEVICE}")
    encoder = pretrain(seqs)
    torch.save(encoder.state_dict(), ROOT / "results/jepa_encoder.pt")

    n_splits = max(2, min(4, len(set(groups)), int(np.bincount(y).min())))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    scores = []
    for tr, te in cv.split(np.zeros(len(y)), y, groups):
        scores.append(finetune_fold(tokens, y, tr, te, len(classes), 0, encoder))
    result = {
        "n_unlabeled_sequences": len(seqs),
        "n_labelled": int(len(y)),
        "device": str(DEVICE),
        "jepa_finetuned_macro_f1": {"mean": float(np.mean(scores)), "std": float(np.std(scores))},
        "reference_supervised_transformer_seed0": 0.814,
        "reference_single_scale_events": 0.903,
        "runtime_s": time.perf_counter() - t0,
    }
    (ROOT / "results/jepa_tess.json").write_text(json.dumps(result, indent=2))
    print(f"JEPA-pretrained transformer: {np.mean(scores):.3f} ± {np.std(scores):.3f} "
          f"(supervised 0.814, features 0.903)")
    print(f"wrote {ROOT / 'results/jepa_tess.json'} ({result['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
