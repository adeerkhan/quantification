#!/usr/bin/env python3
"""Stage 4: does band attribution agree with band necessity?

Shapley values explain one trained model's predictions. Necessity asks a
different question: if the passband were missing from the data entirely, how
much skill would actually be lost? This script measures both on the same split:

* ``shapley``   - mean |phi| per band, from Stage 2's exact band Shapley,
* ``inference`` - mask the band at prediction time, no retraining,
* ``retrain``   - remove the band's features everywhere, retrain, measure the drop.

A band can score high on one and low on another. The rank agreement (Spearman)
is the audit's headline number.

Usage:  uv run python scripts/stage4_necessity.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from quantification.models import macro_f1, make_model
from quantification.multiband import (
    BAND_NAMES,
    BANDS,
    BLOCK,
    COLOR_OFFSET,
    COLOR_PAIRS,
    COUNT_OFFSET,
    band_feature_matrix,
    curves_multiband,
    mask_band,
    with_band_dropout,
)
from quantification.plasticc import load_training

TARGETS = [90, 42, 16, 92, 88]


def main() -> None:
    t0 = time.perf_counter()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    curves = curves_multiband(
        lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
        window=150.0, seed=0,
    )
    y = np.array([c.label for c in curves])
    x, _ = band_feature_matrix(curves)
    tr, te = train_test_split(
        np.arange(len(curves)), test_size=0.3, stratify=y, random_state=0
    )

    rng = np.random.default_rng(11)
    xa, ya = with_band_dropout(x[tr], y[tr], rng, copies=3, p=0.2)
    base = make_model(0).fit(xa, ya)
    base_f1 = macro_f1(y[te], base.predict(x[te]))

    arrays = np.load(ROOT / "results/stage2_arrays.npz")
    phi = np.abs(arrays["phi"]).mean(axis=0)

    report: dict[str, dict] = {
        "baseline_macro_f1": base_f1,
        "bands": {},
    }
    for b in BANDS:
        name = BAND_NAMES[b]

        # inference-only: the trained model sees the band removed
        xm = x.copy()
        mask_band(xm, b)
        infer_f1 = macro_f1(y[te], base.predict(xm[te]))

        # necessity: every feature that involves the band is removed and the
        # model retrains (block, colour pairs containing it, its count)
        drop = set(range(b * BLOCK, (b + 1) * BLOCK))
        drop |= {
            COLOR_OFFSET + k for k, (i, j) in enumerate(COLOR_PAIRS) if b in (i, j)
        }
        drop.add(COUNT_OFFSET + b)
        cols = [c for c in range(x.shape[1]) if c not in drop]
        xa_m, ya_m = with_band_dropout(
            x[tr], y[tr], np.random.default_rng(11), copies=3, p=0.2
        )
        retrained = make_model(0).fit(xa_m[:, cols], ya_m)
        retrain_f1 = macro_f1(y[te], retrained.predict(x[te][:, cols]))

        report["bands"][name] = {
            "shapley_mean_abs": float(phi[b]),
            "inference_f1": infer_f1,
            "inference_drop": base_f1 - infer_f1,
            "retrain_f1": retrain_f1,
            "retrain_drop": base_f1 - retrain_f1,
        }
        print(
            f"{name}: shapley {phi[b]:.4f} | inference drop {base_f1 - infer_f1:+.3f} "
            f"| retrain drop {base_f1 - retrain_f1:+.3f}"
        )

    names = list(report["bands"])
    shap = [report["bands"][n]["shapley_mean_abs"] for n in names]
    retr = [report["bands"][n]["retrain_drop"] for n in names]
    rho, p = spearmanr(shap, retr)
    report["spearman_shapley_vs_retrain"] = {"rho": float(rho), "p": float(p)}
    report["runtime_s"] = time.perf_counter() - t0
    print(f"baseline macro F1 {base_f1:.3f} | Spearman(shapley, retrain) rho={rho:.2f} p={p:.3f}")

    out = ROOT / "results"
    (out / "necessity.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out / 'necessity.json'}")


if __name__ == "__main__":
    main()
