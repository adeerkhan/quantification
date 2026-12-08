#!/usr/bin/env python3
"""Dense-regime gate: the same matched-budget head-to-head on dense curves.

The PLAsTiCC gate failed where a band holds a median of 6 points, so "all
points" was barely more than the turning set. This runs the identical selection
comparison on synthetic curves with 300-700 samples, where compression is
actually possible, to test whether the sparsity claim is regime-dependent.

References: event features on all points and the 64-bin dense baseline.

Usage:  uv run python scripts/gate_dense.py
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

from quantification.features import bin_features, summarize
from quantification.models import macro_f1, make_model
from quantification.quantify import quantify
from quantification.selection import STRATEGIES, select
from quantification.synth import CLASSES, generate_cohort

BUDGETS = (10, 20, 40, 80, 160)
SEEDS = (0, 1, 2)
N_PER_CLASS = 180


def _event_features(t: np.ndarray, y: np.ndarray) -> list[float]:
    return list(summarize(quantify(t, y)).values())


def main() -> None:
    t0 = time.perf_counter()
    out: dict[str, dict[str, list[float]]] = {
        str(k): {s: [] for s in STRATEGIES} for k in BUDGETS
    }
    nodes: dict[str, dict[str, list[float]]] = {
        str(k): {s: [] for s in STRATEGIES} for k in BUDGETS
    }
    refs: dict[str, list[float]] = {"event_all": [], "binned_all": []}

    for seed in SEEDS:
        curves = generate_cohort(N_PER_CLASS, regime="near", seed=seed)
        y = np.array([c.label for c in curves])
        tr, te = train_test_split(
            np.arange(len(curves)), test_size=0.3, stratify=y, random_state=seed
        )

        def score(x: np.ndarray) -> float:
            model = make_model(seed).fit(x[tr], y[tr])
            return macro_f1(y[te], model.predict(x[te]))

        refs["event_all"].append(score(np.array([_event_features(c.t, c.y) for c in curves])))
        refs["binned_all"].append(
            score(np.array([bin_features(quantify(c.t, c.y)) for c in curves]))
        )

        for k in BUDGETS:
            for s in STRATEGIES:
                rows, used = [], []
                for c in curves:
                    idx = select(c.t, c.y, k, s)
                    rows.append(_event_features(c.t[idx], c.y[idx]))
                    used.append(idx.size)
                out[str(k)][s].append(score(np.array(rows)))
                nodes[str(k)][s].append(float(np.mean(used)))
        print(f"seed {seed} done ({time.perf_counter() - t0:.0f}s)")

    report = {
        "budgets": list(BUDGETS),
        "strategies": list(STRATEGIES),
        "seeds": list(SEEDS),
        "classes": list(CLASSES),
        "macro_f1": {
            k: {
                s: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                for s, v in d.items()
            }
            for k, d in out.items()
        },
        "mean_nodes": {
            k: {
                s: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                for s, v in d.items()
            }
            for k, d in nodes.items()
        },
        "references": {
            name: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for name, v in refs.items()
        },
        "runtime_s": time.perf_counter() - t0,
    }
    (ROOT / "results/dense_gate.json").write_text(json.dumps(report, indent=2))

    print(f"\nreferences: event_all {report['references']['event_all']['mean']:.3f} "
          f"binned_all {report['references']['binned_all']['mean']:.3f}")
    for k in BUDGETS:
        row = f"{k:>4} "
        for s in STRATEGIES:
            r = report["macro_f1"][str(k)][s]
            n = report["mean_nodes"][str(k)][s]["mean"]
            row += f"  {r['mean']:.3f}±{r['std']:.3f} ({n:.0f})"
        print(row)
    print(f"wrote {ROOT / 'results/dense_gate.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
