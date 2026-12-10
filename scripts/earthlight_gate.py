#!/usr/bin/env python3
"""Recover a planet's content from its scattered light.

The Earth-light thought experiment in miniature: a rotating, patchy planet emits
disk-integrated light in six bands (``earthshine.simulate_planet``), and the task
is to recover the planet class (earth-like, ocean world, desert, vegetated,
cloudy) from the light curve. Tests both the all-point representation and the
matched-budget event graph.

Usage:  uv run python scripts/earthlight_gate.py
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

from quantification.earthshine import CLASSES, simulate_planet
from quantification.models import macro_f1, make_model
from quantification.multiband import MultiCurve, band_feature_matrix
from quantification.selection import STRATEGIES, resample_curves

N_PER_CLASS = 120
SEEDS = (0, 1)
BUDGETS = (10, 20, 40, 80)


def build(seed: int) -> tuple[list[MultiCurve], np.ndarray]:
    rng = np.random.default_rng(seed)
    curves = []
    for label, kind in enumerate(CLASSES):
        for _ in range(N_PER_CLASS):
            t, flux = simulate_planet(kind, rng)
            bands = {b: (t, flux[:, b]) for b in range(flux.shape[1])}
            curves.append(MultiCurve(object_id=len(curves), label=label, bands=bands))
    rng.shuffle(curves)
    return curves, np.array([c.label for c in curves])


def main() -> None:
    t0 = time.perf_counter()
    report: dict = {
        "classes": list(CLASSES),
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
        ref = make_model(seed).fit(x[tr], y[tr])
        f1 = macro_f1(y[te], ref.predict(x[te]))
        report["references"].setdefault("event_all", []).append(f1)
        print(f"seed {seed}: all-point {f1:.3f}")

        for k in BUDGETS:
            for s in STRATEGIES:
                cs = resample_curves(curves, k, s)
                xs, _ = band_feature_matrix(cs)
                m = make_model(seed).fit(xs[tr], y[tr])
                f1 = macro_f1(y[te], m.predict(xs[te]))
                report["macro_f1"][str(k)].setdefault(s, []).append(f1)
        print(f"seed {seed} done ({time.perf_counter() - t0:.0f}s)")

    def summ(v):
        return {"mean": float(np.mean(v)), "std": float(np.std(v))}

    report["references"] = {k: summ(v) for k, v in report["references"].items()}
    report["macro_f1"] = {k: {s: summ(v) for s, v in d.items()} for k, d in report["macro_f1"].items()}
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/earthlight_gate.json").write_text(json.dumps(report, indent=2))
    for k in BUDGETS:
        row = f"{k:>3} "
        for s in STRATEGIES:
            r = report["macro_f1"][str(k)][s]
            row += f"  {s} {r['mean']:.3f}±{r['std']:.3f}"
        print(row)
    print(f"all-point {report['references']['event_all']['mean']:.3f} | chance {1/len(CLASSES):.2f}")
    print(f"wrote {ROOT / 'results/earthlight_gate.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
