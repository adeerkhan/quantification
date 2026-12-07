#!/usr/bin/env python3
"""Stage 1 smoke test: the same representation on real PLAsTiCC light curves.

Downloads are not handled here; put the public files in data/raw/:

    plasticc_train_lightcurves.csv.gz
    plasticc_train_metadata.csv.gz   (DOI 10.5281/zenodo.2539456)

Usage:  uv run python scripts/stage1_smoke.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import train_test_split

from quantification.features import bin_features, summarize
from quantification.models import make_model, macro_f1, per_class_f1
from quantification.plasticc import curves_for_targets, load_training
from quantification.quantify import quantify

TARGETS = [90, 42, 16, 92, 88]
NAMES = {90: "SN Ia", 42: "AGN", 16: "RR Lyr", 92: "SN II", 88: "microlensing"}
N_PER_CLASS = 200
MIN_POINTS = 8


def matrix(curves, qcs, kind):
    if kind == "events":
        return np.array([list(summarize(q).values()) for q in qcs], dtype=float)
    return np.stack([bin_features(q) for q in qcs])


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    curves = curves_for_targets(
        lc, meta, TARGETS, n_per_class=N_PER_CLASS, min_points=MIN_POINTS, seed=seed
    )
    y = np.array([c.label for c in curves])
    print(f"objects: {len(curves)}")
    print("per class: " + ", ".join(f"{NAMES[t]} {int((y == i).sum())}" for i, t in enumerate(TARGETS)))

    t0 = time.perf_counter()
    qcs = [quantify(c.t, c.y) for c in curves]
    ms = 1000.0 * (time.perf_counter() - t0) / len(curves)

    tr, te = train_test_split(
        np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
    )

    out: dict = {
        "seed": seed,
        "targets": {str(t): NAMES[t] for t in TARGETS},
        "counts": {
            "n": len(curves),
            "train": int(tr.size),
            "test": int(te.size),
            "per_class": {NAMES[t]: int((y == i).sum()) for i, t in enumerate(TARGETS)},
        },
        "timing": {"quantify_ms_per_curve": ms},
        "compression": {
            "nodes_per_sample": float(np.mean([q.n_nodes / q.sample_t.size for q in qcs])),
            "signal_events_per_sample": float(
                np.mean([q.signal_mask.sum() / q.sample_t.size for q in qcs])
            ),
            "edges_per_node": float(np.mean([q.n_edges / q.n_nodes for q in qcs])),
        },
        "models": {},
    }

    for kind in ("events", "bins"):
        x = matrix(curves, qcs, kind)
        clf = make_model(seed).fit(x[tr], y[tr])
        pred = clf.predict(x[te])
        out["models"][kind] = {
            "macro_f1": macro_f1(y[te], pred),
            "per_class_f1": per_class_f1(y[te], pred, list(range(len(TARGETS)))),
        }

    out["models"]["chance"] = {"macro_f1": 1.0 / len(TARGETS)}

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "stage1_plasticc.json").write_text(json.dumps(out, indent=2))

    print(f"quantify: {ms:.1f} ms/curve | nodes/sample {out['compression']['nodes_per_sample']:.2f}")
    for kind in ("events", "bins", "chance"):
        r = out["models"][kind]
        print(f"  {kind:<8} macro F1 {r['macro_f1']:.3f}")
    print("  per class (events): " + " ".join(
        f"{NAMES[t]} {v:.2f}" for t, v in zip(TARGETS, out["models"]["events"]["per_class_f1"])
    ))
    print("  per class (bins):   " + " ".join(
        f"{NAMES[t]} {v:.2f}" for t, v in zip(TARGETS, out["models"]["bins"]["per_class_f1"])
    ))
    print(f"wrote {out_dir / 'stage1_plasticc.json'}")


if __name__ == "__main__":
    main()
