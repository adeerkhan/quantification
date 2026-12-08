#!/usr/bin/env python3
"""Paired ablation: do cross-band colour features help?

Same objects, same split, same model recipe; the only difference is whether the
colour / per-band-count columns are present (the event-only variant keeps them
as constant columns, which the tree model cannot split on).

Usage:  uv run python scripts/ablate_color.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import train_test_split

from quantification.models import macro_f1, make_model
from quantification.multiband import (
    COLOR_OFFSET,
    COUNT_OFFSET,
    band_feature_matrix,
    curves_multiband,
    with_band_dropout,
)
from quantification.plasticc import load_training

TARGETS = [90, 42, 16, 92, 88]
SEEDS = (0, 1, 2)


def main() -> None:
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    out: dict[str, dict[str, float]] = {}
    for seed in SEEDS:
        curves = curves_multiband(
            lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
            window=150.0, seed=seed,
        )
        y = np.array([c.label for c in curves])
        x, _ = band_feature_matrix(curves)
        x_events = x.copy()
        x_events[:, COLOR_OFFSET:COUNT_OFFSET] = 0.0
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        scores = {}
        for name, xm in (("with_color", x), ("events_only", x_events)):
            rng = np.random.default_rng(seed + 11)
            xa, ya = with_band_dropout(xm[tr], y[tr], rng, copies=3, p=0.2)
            model = make_model(seed).fit(xa, ya)
            scores[name] = macro_f1(y[te], model.predict(xm[te]))
        out[str(seed)] = scores
        print(f"seed {seed}: events {scores['events_only']:.3f} -> colour {scores['with_color']:.3f}")
    (ROOT / "results/color_ablation.json").write_text(json.dumps(out, indent=2))
    deltas = [v["with_color"] - v["events_only"] for v in out.values()]
    print(f"mean delta {np.mean(deltas):+.3f} (min {min(deltas):+.3f}, max {max(deltas):+.3f})")


if __name__ == "__main__":
    main()
