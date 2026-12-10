#!/usr/bin/env python3
"""Stage 2 extended to every PLAsTiCC target class.

Same 150-day windows, features and dropout recipe as ``stage2_multiband.py``,
but all true targets instead of five. Classes with fewer than ``MIN_CURVES``
usable curves are dropped and reported. Names are given only where they are
certain; the others stay numeric (``target 15``).

Usage:  uv run python scripts/stage2_14class.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from quantification.models import macro_f1, make_model, per_class_f1
from quantification.multiband import (
    band_feature_matrix,
    curves_multiband,
    with_band_dropout,
)
from quantification.plasticc import load_training

KNOWN_NAMES = {90: "SN Ia", 42: "AGN", 16: "RR Lyr", 92: "SN II", 88: "Microlensing"}
MIN_CURVES = 10
N_PER_CLASS = 180
SEED = 0


def main() -> None:
    t0 = time.perf_counter()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    targets = sorted(int(t) for t in meta["true_target"].unique())
    curves = curves_multiband(
        lc, meta, targets, n_per_class=N_PER_CLASS, min_bands=3, min_points=3,
        window=150.0, seed=SEED,
    )
    y_raw = np.array([c.label for c in curves])
    counts = np.bincount(y_raw, minlength=len(targets))
    keep = np.where(counts >= MIN_CURVES)[0]
    dropped = {targets[i]: int(counts[i]) for i in range(len(targets)) if i not in keep}
    remap = {int(old): new for new, old in enumerate(keep)}
    curves = [c for c in curves if c.label in remap]
    for c in curves:
        c.label = remap[c.label]
    classes = [targets[i] for i in keep]
    names = [KNOWN_NAMES.get(t, f"target {t}") for t in classes]
    y = np.array([c.label for c in curves])
    print(f"{len(curves)} objects, {len(classes)} classes (dropped {dropped})")
    print("counts: " + ", ".join(f"{n} {int((y == i).sum())}" for i, n in enumerate(names)))

    x, _ = band_feature_matrix(curves)
    tr, te = train_test_split(
        np.arange(len(curves)), test_size=0.3, stratify=y, random_state=SEED
    )
    clean = make_model(SEED).fit(x[tr], y[tr])
    rng = np.random.default_rng(SEED + 11)
    xa, ya = with_band_dropout(x[tr], y[tr], rng, copies=3, p=0.2)
    dropout = make_model(SEED).fit(xa, ya)

    pred_clean = clean.predict(x[te])
    pred = dropout.predict(x[te])
    report = {
        "n_objects": len(curves),
        "classes": [int(t) for t in classes],
        "class_names": names,
        "dropped": {str(k): v for k, v in dropped.items()},
        "chance_macro_f1": 1.0 / len(classes),
        "clean_macro_f1": macro_f1(y[te], pred_clean),
        "dropout_macro_f1": macro_f1(y[te], pred),
        "per_class_f1": per_class_f1(y[te], pred, list(range(len(classes)))),
        "runtime_s": 0.0,
    }
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/stage2_14class.json").write_text(json.dumps(report, indent=2))
    np.savez(
        ROOT / "results/stage2_14class_arrays.npz",
        y_test=y[te], pred_test=pred, cm=confusion_matrix(y[te], pred, labels=list(range(len(classes)))),
    )
    print(f"clean {report['clean_macro_f1']:.3f} | dropout {report['dropout_macro_f1']:.3f} (chance {report['chance_macro_f1']:.3f})")
    print("per class: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(names, report["per_class_f1"])))
    print(f"wrote {ROOT / 'results/stage2_14class.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
