#!/usr/bin/env python3
"""Multi-scale persistence features on sparse multi-band PLAsTiCC.

The dense TESS test showed the scale-graph summaries do not beat single-scale
event features there. Sparse, gappy, multi-band light is the opposite regime:
long trends coexist with short events, which is what a scale hierarchy is for.

Usage:  uv run python scripts/scalegraph_plasticc.py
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

from quantification.models import macro_f1, make_model
from quantification.multiband import BANDS, BLOCK, band_feature_matrix, curves_multiband
from quantification.plasticc import load_training
from quantification.scalegraph import scale_features

TARGETS = [90, 42, 16, 92, 88]
SEEDS = (0, 1, 2)
N_CLASSES = len(TARGETS)


def scale_matrix(curves) -> np.ndarray:
    width = len(scale_features(np.arange(10.0), np.zeros(10) + np.sin(np.arange(10.0))))
    x = np.full((len(curves), len(BANDS) * width + 1), np.nan)
    for i, c in enumerate(curves):
        for b, (t, y) in c.bands.items():
            x[i, b * width : (b + 1) * width] = scale_features(t, y)
        x[i, -1] = len(c.bands)
    return x


def main() -> None:
    t0 = time.perf_counter()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    results = {"events": [], "scale": [], "both": []}
    for seed in SEEDS:
        curves = curves_multiband(
            lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
            window=150.0, seed=seed,
        )
        y = np.array([c.label for c in curves])
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        xe, _ = band_feature_matrix(curves)
        xs = scale_matrix(curves)
        for name, x in (("events", xe), ("scale", xs), ("both", np.hstack([xe, xs]))):
            model = make_model(seed).fit(x[tr], y[tr])
            results[name].append(macro_f1(y[te], model.predict(x[te])))
        print(f"seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)

    report = {
        "n_classes": N_CLASSES,
        "seeds": list(SEEDS),
        "results": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_seed": v}
                    for k, v in results.items()},
        "runtime_s": time.perf_counter() - t0,
    }
    (ROOT / "results/scalegraph_plasticc.json").write_text(json.dumps(report, indent=2))
    for k, v in report["results"].items():
        print(f"  {k:7s}: {v['mean']:.3f} ± {v['std']:.3f}")
    print(f"wrote {ROOT / 'results/scalegraph_plasticc.json'}")


if __name__ == "__main__":
    main()
