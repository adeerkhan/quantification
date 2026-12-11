#!/usr/bin/env python3
"""Can the event graph see surface patchiness, which colour cannot?

Every planet has the same class mixture and therefore the same mean spectrum;
only the spatial arrangement of the surface types differs (well-mixed →
clustered). The rotation modulation is the only clue, so this task isolates
time-structured content from colour content.

Usage:  uv run python scripts/earthlight_patchiness.py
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

from quantification.earthshine import simulate_planet
from quantification.models import macro_f1, make_model
from quantification.multiband import MultiCurve, band_feature_matrix
from quantification.selection import STRATEGIES, resample_curves

LEVELS = (0.0, 0.5, 1.0)
NAMES = ["well-mixed", "mixed", "clustered"]
N_PER_CLASS = 120
SEEDS = (0, 1)
BUDGETS = (10, 20, 40, 80)


def build(seed: int) -> tuple[list[MultiCurve], np.ndarray]:
    rng = np.random.default_rng(seed)
    curves = []
    for label, level in enumerate(LEVELS):
        for _ in range(N_PER_CLASS):
            t, flux = simulate_planet("earth-like", rng, patchiness=level)
            bands = {b: (t, flux[:, b]) for b in range(flux.shape[1])}
            curves.append(MultiCurve(object_id=len(curves), label=label, bands=bands))
    order = rng.permutation(len(curves))
    return [curves[i] for i in order], np.array([curves[i].label for i in order])


def main() -> None:
    t0 = time.perf_counter()
    report: dict = {
        "levels": list(LEVELS),
        "names": NAMES,
        "budgets": list(BUDGETS),
        "strategies": list(STRATEGIES),
        "macro_f1": {str(k): {} for k in BUDGETS},
        "references": {},
    }
    for seed in SEEDS:
        curves, y = build(seed)
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        x, _ = band_feature_matrix(curves)
        f1 = macro_f1(y[te], make_model(seed).fit(x[tr], y[tr]).predict(x[te]))
        report["references"].setdefault("event_all", []).append(f1)
        print(f"seed {seed}: all-point {f1:.3f}")

        for k in BUDGETS:
            for s in STRATEGIES:
                xs, _ = band_feature_matrix(resample_curves(curves, k, s))
                f1 = macro_f1(y[te], make_model(seed).fit(xs[tr], y[tr]).predict(xs[te]))
                report["macro_f1"][str(k)].setdefault(s, []).append(f1)
        print(f"seed {seed} done ({time.perf_counter() - t0:.0f}s)")

    def summ(v):
        return {"mean": float(np.mean(v)), "std": float(np.std(v))}

    report["references"] = {k: summ(v) for k, v in report["references"].items()}
    report["macro_f1"] = {k: {s: summ(v) for s, v in d.items()} for k, d in report["macro_f1"].items()}
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/earthlight_patchiness.json").write_text(json.dumps(report, indent=2))
    for k in BUDGETS:
        row = f"{k:>3} "
        for s in STRATEGIES:
            r = report["macro_f1"][str(k)][s]
            row += f"  {s} {r['mean']:.3f}±{r['std']:.3f}"
        print(row)
    print(f"all-point {report['references']['event_all']['mean']:.3f} | chance {1/len(LEVELS):.2f}")
    print(f"wrote {ROOT / 'results/earthlight_patchiness.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
