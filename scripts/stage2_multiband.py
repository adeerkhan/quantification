#!/usr/bin/env python3
"""Stage 2: six PLAsTiCC passbands as channels, with exact band Shapley.

Builds per-band event summaries for five classes, trains a single multi-band
classifier (with band dropout, so it handles missing channels), compares it with
one classifier per band, and attributes each prediction to the six bands.

Usage:  uv run python scripts/stage2_multiband.py [seed]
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

from quantification.models import make_model, macro_f1, per_class_f1
from quantification.multiband import (
    BAND_NAMES,
    BANDS,
    BLOCK,
    band_feature_matrix,
    band_feature_names,
    band_shapley,
    curves_multiband,
    with_band_dropout,
)
from quantification.plasticc import load_training

TARGETS = [90, 42, 16, 92, 88]
NAMES = {90: "SN Ia", 42: "AGN", 16: "RR Lyr", 92: "SN II", 88: "Microlensing"}
CLASS_NAMES = [NAMES[t] for t in TARGETS]
N_PER_CLASS = 180


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = np.random.default_rng(seed + 11)

    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    curves = curves_multiband(
        lc,
        meta,
        TARGETS,
        n_per_class=N_PER_CLASS,
        min_bands=3,
        min_points=3,
        window=150.0,
        seed=seed,
    )
    y = np.array([c.label for c in curves])
    print(f"objects {len(curves)} | " + ", ".join(
        f"{CLASS_NAMES[i]} {int((y == i).sum())}" for i in range(len(TARGETS))
    ))

    t0 = time.perf_counter()
    x, qcs = band_feature_matrix(curves)
    ms = 1000.0 * (time.perf_counter() - t0) / len(curves)

    tr, te = train_test_split(
        np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
    )

    clean = make_model(seed).fit(x[tr], y[tr])
    xa, ya = with_band_dropout(x[tr], y[tr], rng, copies=3, p=0.2)
    dropout = make_model(seed).fit(xa, ya)

    models: dict[str, dict] = {}
    for name, model in (("all_bands_clean", clean), ("all_bands_dropout", dropout)):
        pred = model.predict(x[te])
        models[name] = {
            "macro_f1": macro_f1(y[te], pred),
            "per_class_f1": per_class_f1(y[te], pred, list(range(len(TARGETS)))),
        }

    single_band: dict[str, dict] = {}
    for b in BANDS:
        present_tr = ~np.isnan(x[tr, b * BLOCK])
        present_te = ~np.isnan(x[te, b * BLOCK])
        if present_te.sum() < 15 or present_tr.sum() < 40:
            continue
        cols = slice(b * BLOCK, (b + 1) * BLOCK)
        clf = make_model(seed).fit(x[tr][present_tr][:, cols], y[tr][present_tr])
        pred = clf.predict(x[te][present_te][:, cols])
        single_band[BAND_NAMES[b]] = {
            "macro_f1": macro_f1(y[te][present_te], pred),
            "n_test": int(present_te.sum()),
            "per_class_f1": per_class_f1(
                y[te][present_te], pred, list(range(len(TARGETS)))
            ),
        }

    pred_te = dropout.predict(x[te])
    proba_te = dropout.predict_proba(x[te])
    phi = np.zeros((te.size, len(BANDS)))
    for k, i in enumerate(te):
        phi[k] = band_shapley(dropout, x[i], int(y[i]))

    mean_signed = {}
    mean_abs = {}
    n_correct = {}
    for c, name in enumerate(CLASS_NAMES):
        mask = y[te] == c
        mean_signed[name] = phi[mask].mean(axis=0).tolist()
        mean_abs[name] = np.abs(phi[mask]).mean(axis=0).tolist()
        n_correct[name] = int((pred_te[mask] == c).sum())

    report = {
        "seed": seed,
        "targets": {str(t): NAMES[t] for t in TARGETS},
        "counts": {
            "n": len(curves),
            "train": int(tr.size),
            "test": int(te.size),
            "per_class": {CLASS_NAMES[i]: int((y == i).sum()) for i in range(len(TARGETS))},
        },
        "timing": {"features_ms_per_curve": ms},
        "compression": {
            "bands_per_object": float(np.mean([len(c.bands) for c in curves])),
            "detections_per_band": float(
                np.mean([sum(t.size for t, _ in c.bands.values()) / len(c.bands) for c in curves])
            ),
        },
        "models": models,
        "single_band": single_band,
        "shapley": {
            "bands": [BAND_NAMES[b] for b in BANDS],
            "classes": CLASS_NAMES,
            "mean_signed": mean_signed,
            "mean_abs": mean_abs,
            "n_correct": n_correct,
        },
        "feature_names": band_feature_names(),
    }

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "stage2_multiband.json").write_text(json.dumps(report, indent=2))
    np.savez(
        out_dir / "stage2_arrays.npz",
        phi=phi,
        y_test=y[te],
        pred_test=pred_te,
        proba_test=proba_te,
        test_idx=te,
        y_all=y,
    )

    print(f"features: {ms:.1f} ms/curve | bands/object {report['compression']['bands_per_object']:.1f}")
    for name in ("all_bands_clean", "all_bands_dropout"):
        print(f"  {name:<20} macro F1 {models[name]['macro_f1']:.3f}")
    print("  per band: " + "  ".join(
        f"{b} {r['macro_f1']:.2f} (n={r['n_test']})" for b, r in single_band.items()
    ))
    for name in CLASS_NAMES:
        signed = mean_signed[name]
        top = np.argsort(signed)[::-1][:2]
        print(
            f"  {name:<12} shapley +{BAND_NAMES[BANDS[top[0]]]} {signed[top[0]]:+.3f}"
            f" +{BAND_NAMES[BANDS[top[1]]]} {signed[top[1]]:+.3f} | n_correct {n_correct[name]}"
        )
    print(f"wrote {out_dir / 'stage2_multiband.json'}")


if __name__ == "__main__":
    main()
