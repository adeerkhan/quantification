#!/usr/bin/env python3
"""Train the hierarchical GNN on six-band PLAsTiCC curves.

Same 900 objects and split as Stage 2, band dropout in training (as the Stage 2
dropout model), early stopping on a held-out slice of train, three seeds. The
comparison is the colour-feature GBDT, which averages 0.756 macro F1 over the
same seeds.

Usage:  uv run python scripts/train_gnn.py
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

from quantification.gnn import BAND_FEATURES, N_BAND, HierarchicalGNN, band_graph, collate
from quantification.models import macro_f1, per_class_f1
from quantification.multiband import BAND_NAMES, curves_multiband
from quantification.plasticc import load_training

TARGETS = [90, 42, 16, 92, 88]
CLASS_NAMES = ["SN Ia", "AGN", "RR Lyr", "SN II", "Microlensing"]
SEEDS = (0, 1, 2)
EPOCHS = 60
PATIENCE = 15
BATCH = 32
BAND_DROP = 0.2


def _predict(model: HierarchicalGNN, store, indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, attns = [], []
    with torch.no_grad():
        for lo in range(0, len(indices), 128):
            chunk = indices[lo : lo + 128]
            batch = collate(chunk, store)
            out, attn = model(batch)
            logits.append(out)
            attns.append(attn.mean(dim=1))  # average over heads -> (B, 6, 6)
    return (
        torch.cat(logits).argmax(dim=1).numpy(),
        torch.cat(logits).numpy(),
        torch.cat(attns).numpy(),
    )


def train_one(
    seed: int, curves, y: np.ndarray, tr: np.ndarray, te: np.ndarray, variant: str = "hybrid"
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    store = {}
    for i, c in enumerate(curves):
        for b, (t, yy) in c.bands.items():
            store[(i, b)] = band_graph(t, yy)
    tr_fit, tr_val = train_test_split(
        tr, test_size=0.15, stratify=y[tr], random_state=seed
    )
    yt = torch.from_numpy(y)

    model = HierarchicalGNN(
        band_feat_dim=BAND_FEATURES if variant == "hybrid" else 0
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    rng = np.random.default_rng(seed + 11)

    history = {"val_f1": [], "train_loss": []}
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(tr_fit)
        losses = []
        for lo in range(0, order.size, BATCH):
            idx = [int(v) for v in order[lo : lo + BATCH]]
            batch = collate(idx, store, band_drop=BAND_DROP, rng=rng)
            opt.zero_grad()
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, yt[idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        pred, _, _ = _predict(model, store, [int(v) for v in tr_val])
        val_f1 = macro_f1(y[tr_val], pred)
        history["val_f1"].append(val_f1)
        history["train_loss"].append(float(np.mean(losses)))
        if val_f1 > best + 1e-4:
            best, best_epoch, bad = val_f1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    pred, proba, attn = _predict(model, store, [int(v) for v in te])
    return {
        "seed": seed,
        "variant": variant,
        "macro_f1": macro_f1(y[te], pred),
        "per_class_f1": per_class_f1(y[te], pred, list(range(len(TARGETS)))),
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "epochs_run": len(history["val_f1"]),
        "val_f1_best": float(best),
        "history": history,
        "pred": pred,
        "proba": proba,
        "attn": attn,
        "y_test": y[te],
        "runtime_s": time.perf_counter() - t0,
    }


def main() -> None:
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    variants = ("graph", "hybrid")
    runs: dict[str, list[dict]] = {v: [] for v in variants}
    for seed in SEEDS:
        curves = curves_multiband(
            lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
            window=150.0, seed=seed,
        )
        y = np.array([c.label for c in curves])
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        for variant in variants:
            run = train_one(seed, curves, y, tr, te, variant)
            runs[variant].append(run)
            print(
                f"seed {seed} [{variant}]: macro F1 {run['macro_f1']:.3f} "
                f"(best epoch {run['best_epoch']}, val {run['val_f1_best']:.3f}, "
                f"{run['params']} params, {run['runtime_s']:.0f}s)"
            )

    out = ROOT / "results"
    report = {
        "seeds": list(SEEDS),
        "class_names": CLASS_NAMES,
        "bands": [BAND_NAMES[b] for b in range(N_BAND)],
        "variants": {},
        "reference": {"colour_gbdt_mean_over_seeds": 0.756},
    }
    npz = {}
    for variant in variants:
        f1 = [r["macro_f1"] for r in runs[variant]]
        report["variants"][variant] = {
            "macro_f1": {
                "mean": float(np.mean(f1)),
                "std": float(np.std(f1)),
                "per_seed": f1,
            },
            "params": runs[variant][0]["params"],
            "runs": [
                {k: v for k, v in r.items() if k not in ("pred", "proba", "attn", "y_test")}
                for r in runs[variant]
            ],
        }
        for r in runs[variant]:
            npz[f"attn_seed{r['seed']}_{variant}"] = r["attn"]
            npz[f"y_seed{r['seed']}_{variant}"] = r["y_test"]
    (out / "gnn.json").write_text(json.dumps(report, indent=2))
    np.savez(out / "gnn_attention.npz", **npz)
    for variant in variants:
        m = report["variants"][variant]["macro_f1"]
        print(f"{variant}: mean macro F1 {m['mean']:.3f} ± {m['std']:.3f}")
    print(f"wrote {out / 'gnn.json'}")


if __name__ == "__main__":
    main()
