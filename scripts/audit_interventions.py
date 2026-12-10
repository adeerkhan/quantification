#!/usr/bin/env python3
"""Intervention audit of the six-band colour model.

The model is trained once on clean curves, then the test curves are physically
meaningful interventions and re-scored (no retraining, like the deletion audit):

* ``reverse``   - mirror the time axis (rise and decay swap),
* ``stretch_half`` / ``stretch_double`` - halve / double every timescale,
* ``restframe`` - compress time by 1/(1+z), using the true redshift,
* ``shuffle``   - permute flux values across times (destroys order, keeps the
  marginal distribution): the destructive control.

Usage:  uv run python scripts/audit_interventions.py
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
SEED = 0
INTERVENTIONS = ("reverse", "stretch_half", "stretch_double", "restframe", "shuffle")


def _transform(curve: MultiCurve, name: str, z: float, rng: np.random.Generator) -> MultiCurve:
    bands = {}
    for b, (t, y) in curve.bands.items():
        if name == "reverse":
            t2, y2 = t, y[::-1]
        elif name == "stretch_half":
            t2, y2 = t * 0.5, y
        elif name == "stretch_double":
            t2, y2 = t * 2.0, y
        elif name == "restframe":
            t2, y2 = t / (1.0 + z), y
        elif name == "shuffle":
            t2, y2 = t, rng.permutation(y)
        else:
            raise ValueError(name)
        bands[b] = (t2, y2)
    return MultiCurve(curve.object_id, curve.label, bands)


def main() -> None:
    t0 = time.perf_counter()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    curves = curves_multiband(
        lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
        window=150.0, seed=SEED,
    )
    z_of = dict(zip(meta["object_id"], meta["true_z"]))
    y = np.array([c.label for c in curves])
    x, _ = band_feature_matrix(curves)
    tr, te = train_test_split(
        np.arange(len(curves)), test_size=0.3, stratify=y, random_state=SEED
    )
    rng = np.random.default_rng(SEED + 11)
    xa, ya = with_band_dropout(x[tr], y[tr], rng, copies=3, p=0.2)
    model = make_model(SEED).fit(xa, ya)
    proba = model.predict_proba(x[te])
    clean = model.predict(x[te])
    clean_f1 = macro_f1(y[te], clean)
    clean_p = float(np.mean(proba[np.arange(te.size), y[te]]))
    print(f"clean: macro F1 {clean_f1:.3f}, mean true-class p {clean_p:.3f}")

    report: dict = {
        "clean": {
            "macro_f1": clean_f1,
            "mean_true_p": clean_p,
            "per_class_f1": per_class_f1(y[te], clean, list(range(len(TARGETS)))),
        },
        "interventions": {},
    }
    for name in INTERVENTIONS:
        rng = np.random.default_rng(SEED + 7)
        modified = [
            _transform(c, name, float(z_of.get(c.object_id, 0.0)), rng) for c in curves
        ]
        xm, _ = band_feature_matrix(modified)
        pm = model.predict_proba(xm[te])
        pred = model.predict(xm[te])
        f1 = macro_f1(y[te], pred)
        report["interventions"][name] = {
            "macro_f1": f1,
            "delta": f1 - clean_f1,
            "mean_true_p": float(np.mean(pm[np.arange(te.size), y[te]])),
            "per_class_f1": per_class_f1(y[te], pred, list(range(len(TARGETS)))),
        }
        print(
            f"{name:14s}: F1 {f1:.3f} ({f1 - clean_f1:+.3f}), "
            f"mean true p {report['interventions'][name]['mean_true_p']:.3f}"
        )

    report["class_names"] = CLASS_NAMES
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/audit_interventions.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {ROOT / 'results/audit_interventions.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
