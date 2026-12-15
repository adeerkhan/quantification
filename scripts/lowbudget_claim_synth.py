#!/usr/bin/env python3
"""Replicate the low-budget claim (C1a) on dense synthetic curves.

Same protocol as ``lowbudget_claim.py``: pre-registered claim and falsifier,
bootstrap paired differences turning minus uniform at equal budget, 3-fold
cross-validation inside each replicate. Synthetic curves are independent, so
the bootstrap resamples curves rather than stars.

Claim: at 10 events per curve, turning-point selection beats uniform subsampling.
Falsifier: the 95% CI of the paired difference contains zero at budget 10.

Usage:  uv run python scripts/lowbudget_claim_synth.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from quantification.features import summarize
from quantification.models import macro_f1
from quantification.quantify import quantify
from quantification.selection import select
from quantification.synth import generate_cohort

N_PER_CLASS = 200
BUDGETS = (10, 20)
BOOTSTRAPS = 100
SEED = 0


def feats(t, y, k=None, strategy=None):
    if k is not None:
        idx = select(t, y, k, strategy)
        t, y = t[idx], y[idx]
    return list(summarize(quantify(t, y)).values())


def main() -> None:
    t0 = time.perf_counter()
    cohort = generate_cohort(N_PER_CLASS, regime="near", seed=SEED)
    y = np.array([c.label for c in cohort])
    conditions = {"full": np.array([feats(c.t, c.y) for c in cohort])}
    for k in BUDGETS:
        for s in ("turning", "uniform"):
            conditions[f"{s}_{k}"] = np.array([feats(c.t, c.y, k, s) for c in cohort])
    print(f"{len(cohort)} curves, {len(conditions)} conditions "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    per_cond: dict[str, list[float]] = {n: [] for n in conditions}
    per_budget: dict[int, list[float]] = {k: [] for k in BUDGETS}
    n = len(y)
    for b in range(BOOTSTRAPS):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(rng.integers(1e6)))
        fold_scores: dict[str, list[float]] = {name: [] for name in conditions}
        for tr, te in cv.split(np.zeros(n), yb):
            for name, x in conditions.items():
                xb = x[idx]
                m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
                m.fit(xb[tr], yb[tr])
                fold_scores[name].append(macro_f1(yb[te], m.predict(xb[te])))
        for name, scores in fold_scores.items():
            per_cond[name].append(float(np.mean(scores)))
        for k in BUDGETS:
            per_budget[k].append(per_cond[f"turning_{k}"][-1] - per_cond[f"uniform_{k}"][-1])
        if (b + 1) % 20 == 0:
            print(f"  bootstrap {b + 1}/{BOOTSTRAPS} ({time.perf_counter() - t0:.0f}s)", flush=True)

    report: dict = {
        "claim": "at 10 events per curve, turning-point selection beats uniform subsampling (dense synthetic)",
        "falsifier": "95% CI of the paired difference contains zero at budget 10",
        "protocol": {"bootstrap_replicates": BOOTSTRAPS, "folds": 3, "n_curves": int(n), "seed": SEED},
        "budgets": list(BUDGETS),
        "conditions": {},
        "differences": {},
    }
    for name, values in per_cond.items():
        arr = np.asarray(values)
        report["conditions"][name] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    for k in BUDGETS:
        d = np.asarray(per_budget[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        report["differences"][str(k)] = {
            "mean_difference": float(d.mean()),
            "ci95": [float(lo), float(hi)],
            "win_rate": float((d > 0).mean()),
        }
        print(f"budget {k:2d}: turning - uniform = {d.mean():+.3f} "
              f"CI [{lo:+.3f}, {hi:+.3f}] win rate {float((d > 0).mean()):.2f}")
    report["claim_supported"] = bool(report["differences"]["10"]["ci95"][0] > 0)
    print("full curve reference:", f"{report['conditions']['full']['mean']:.3f}")
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/lowbudget_claim_synth.json").write_text(json.dumps(report, indent=2))
    print(f"claim supported: {report['claim_supported']} | "
          f"wrote {ROOT / 'results/lowbudget_claim_synth.json'}")


if __name__ == "__main__":
    main()
