#!/usr/bin/env python3
"""Early-time classification: how much skill before the full window?

Each object's 150-day window is truncated at a fraction of its span, features
are rebuilt from the surviving prefix (colour and counts included), and the
same dropout-trained classifier is scored. The question is how fast the event
representation accumulates evidence, and what it costs to stop early.

Usage:  uv run python scripts/early_classify.py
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

from quantification.models import macro_f1, make_model, per_class_f1
from quantification.multiband import (
    MultiCurve,
    band_feature_matrix,
    curves_multiband,
    with_band_dropout,
)
from quantification.plasticc import load_training

TARGETS = [90, 42, 16, 92, 88]
CLASS_NAMES = ["SN Ia", "AGN", "RR Lyr", "SN II", "Microlensing"]
SEEDS = (0, 1, 2)
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def cut(curve: MultiCurve, frac: float) -> MultiCurve:
    bands = {}
    for b, (t, y) in curve.bands.items():
        lo, hi = float(t.min()), float(t.max())
        keep = t <= lo + frac * (hi - lo)
        if keep.sum() >= 3:
            bands[b] = (t[keep], y[keep])
    return MultiCurve(curve.object_id, curve.label, bands)


def main() -> None:
    t0 = time.perf_counter()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    out: dict[str, dict[str, list[float]]] = {str(f): {"f1": [], "pts": [], "bands": []} for f in FRACTIONS}
    per_class: dict[str, list[float]] = {str(f): [] for f in FRACTIONS}
    for seed in SEEDS:
        curves = curves_multiband(
            lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
            window=150.0, seed=seed,
        )
        y = np.array([c.label for c in curves])
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        for frac in FRACTIONS:
            cut_curves = [cut(c, frac) for c in curves]
            x, _ = band_feature_matrix(cut_curves)
            rng = np.random.default_rng(seed + 11)
            xa, ya = with_band_dropout(x[tr], y[tr], rng, copies=3, p=0.2)
            model = make_model(seed).fit(xa, ya)
            pred = model.predict(x[te])
            out[str(frac)]["f1"].append(macro_f1(y[te], pred))
            out[str(frac)]["pts"].append(
                float(np.mean([sum(t.size for t, _ in c.bands.values()) for c in cut_curves]))
            )
            out[str(frac)]["bands"].append(
                float(np.mean([len(c.bands) for c in cut_curves]))
            )
            if seed == 0:
                per_class[str(frac)] = per_class_f1(y[te], pred, list(range(len(TARGETS))))
        print(f"seed {seed} done ({time.perf_counter() - t0:.0f}s)")

    report = {
        "fractions": list(FRACTIONS),
        "seeds": list(SEEDS),
        "class_names": CLASS_NAMES,
        "macro_f1": {
            k: {"mean": float(np.mean(v["f1"])), "std": float(np.std(v["f1"])), "per_seed": v["f1"]}
            for k, v in out.items()
        },
        "mean_points_per_object": {k: float(np.mean(v["pts"])) for k, v in out.items()},
        "mean_bands_per_object": {k: float(np.mean(v["bands"])) for k, v in out.items()},
        "per_class_f1_seed0": per_class,
        "runtime_s": time.perf_counter() - t0,
    }
    (ROOT / "results/early_classify.json").write_text(json.dumps(report, indent=2))
    for k in FRACTIONS:
        m = report["macro_f1"][str(k)]
        print(
            f"fraction {k:.2f}: F1 {m['mean']:.3f} ± {m['std']:.3f} "
            f"({report['mean_points_per_object'][str(k)]:.1f} pts, "
            f"{report['mean_bands_per_object'][str(k)]:.1f} bands/object)"
        )
    print(f"wrote {ROOT / 'results/early_classify.json'}")


if __name__ == "__main__":
    main()
