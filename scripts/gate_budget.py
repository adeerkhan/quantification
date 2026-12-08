#!/usr/bin/env python3
"""Stage 3: matched-budget sparsity head-to-head.

At the same per-band node cap, which points should the graph keep?

* turning  - turning points (most prominent first) + endpoints,
* uniform  - evenly spaced detections (the no-method baseline),
* degree   - highest natural-visibility degree (all-point HVG under a cap).

References with no cap: event features on every detection (the current
pipeline) and all-point HVG degree descriptors (the prior-art representation).

Usage:  uv run python scripts/stage3_budget.py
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
from quantification.multiband import band_feature_matrix, curves_multiband
from quantification.plasticc import load_training
from quantification.selection import STRATEGIES, hvg_feature_matrix, resample_curves

TARGETS = [90, 42, 16, 92, 88]
BUDGETS = (4, 5, 6, 8, 10)
SEEDS = (0, 1, 2)


def _score(x: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, seed: int) -> float:
    model = make_model(seed).fit(x[tr], y[tr])
    return macro_f1(y[te], model.predict(x[te]))


def main() -> None:
    t0 = time.perf_counter()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )

    budgets = {str(k): {s: [] for s in STRATEGIES} for k in BUDGETS}
    nodes = {str(k): {s: [] for s in STRATEGIES} for k in BUDGETS}
    refs: dict[str, list[float]] = {"event_all": [], "hvg_all": []}

    for seed in SEEDS:
        curves = curves_multiband(
            lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
            window=150.0, seed=seed,
        )
        y = np.array([c.label for c in curves])
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )
        x_all, _ = band_feature_matrix(curves)
        refs["event_all"].append(_score(x_all, y, tr, te, seed))
        refs["hvg_all"].append(_score(hvg_feature_matrix(curves), y, tr, te, seed))

        for k in BUDGETS:
            for s in STRATEGIES:
                cs = resample_curves(curves, k, s)
                x, _ = band_feature_matrix(cs)
                budgets[str(k)][s].append(_score(x, y, tr, te, seed))
                nodes[str(k)][s].append(
                    float(np.mean([t.size for c in cs for t, _ in c.bands.values()]))
                )
        print(f"seed {seed} done  ({time.perf_counter() - t0:.0f}s)")

    def summary(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        return {
            s: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for s, v in values.items()
        }

    report = {
        "budgets": list(BUDGETS),
        "strategies": list(STRATEGIES),
        "seeds": list(SEEDS),
        "n_objects": len(curves),
        "classes": ["SN Ia", "AGN", "RR Lyr", "SN II", "Microlensing"],
        "macro_f1": {k: summary(v) for k, v in budgets.items()},
        "mean_nodes_per_band": {k: summary(v) for k, v in nodes.items()},
        "references": {
            name: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for name, v in refs.items()
        },
        "runtime_s": time.perf_counter() - t0,
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "budget_headtohead.json").write_text(json.dumps(report, indent=2))

    print("\nmacro F1 (mean over seeds), references: "
          f"event_all {report['references']['event_all']['mean']:.3f}  "
          f"hvg_all {report['references']['hvg_all']['mean']:.3f}")
    header = "budget " + "".join(f"{s:>16}" for s in STRATEGIES)
    print(header)
    for k in BUDGETS:
        row = f"{k:>6} "
        for s in STRATEGIES:
            m = report["macro_f1"][str(k)][s]["mean"]
            sd = report["macro_f1"][str(k)][s]["std"]
            n = report["mean_nodes_per_band"][str(k)][s]["mean"]
            row += f"  {m:.3f}±{sd:.3f} ({n:.1f})"
        print(row)
    print(f"wrote {out / 'budget_headtohead.json'}  ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
