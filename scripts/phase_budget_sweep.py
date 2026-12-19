#!/usr/bin/env python3
"""How low can the phase-aware budget go? A sweep from 5 to 40 nodes.

The C15 confirmation is anchored at budgets 10/20/40. This sweep fills the
curve (5, 8, 10, 15, 20, 40) for the phase selector and for uniform sampling on
the EB cohort, with the same corpus, classifier, star-cluster bootstrap and
folds. It answers: what is the minimum event budget at which phase-spread
extrema recover most of the full-curve skill?

30 replicates per budget; exploratory sweep, not a new confirmatory claim.

Usage:  uv run python scripts/phase_budget_sweep.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from quantification.features import summarize
from quantification.models import macro_f1
from quantification.quantify import quantify
from quantification.selection import select

MANIFEST = ROOT / "data/raw/kepler_eb/manifest.csv"
N_MAX = 2000
BUDGETS = (5, 8, 10, 15, 20, 40)
SELECTORS = ("phase", "uniform")
BOOTSTRAPS = 30
SEED = 0


def _load(path: str):
    data = np.loadtxt(ROOT / path, delimiter=",", skiprows=1)
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > N_MAX:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, N_MAX)).astype(int))
        t, y = t[idx], y[idx]
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], y[keep]


def feats(t, y, k=None, strategy=None, period=None):
    if k is not None:
        idx = select(t, y, k, strategy, period)
        t, y = t[idx], y[idx]
    return list(summarize(quantify(t, y)).values())


def main() -> None:
    t0 = time.perf_counter()
    rows = list(csv.DictReader(MANIFEST.open()))
    classes = sorted({r["class"] for r in rows})
    label_of = {c: i for i, c in enumerate(classes)}
    curves = []
    for r in rows:
        t, y = _load(r["file"])
        curves.append((r["name"], label_of[r["class"]], t, y, float(r["period"])))
    y = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    stars = np.unique(groups)

    conditions = {"full": np.array([feats(t, yy) for _, _, t, yy, _ in curves])}
    for k in BUDGETS:
        for s in SELECTORS:
            conditions[f"{s}_{k}"] = np.array(
                [feats(t, yy, k, s, p) for _, _, t, yy, p in curves]
            )
    print(f"{len(curves)} curves, {len(stars)} stars, {len(conditions)} conditions "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    per_cond: dict[str, list[float]] = {n: [] for n in conditions}
    for b in range(BOOTSTRAPS):
        sample = rng.choice(stars, size=stars.size, replace=True)
        idx = np.concatenate([np.where(groups == s)[0] for s in sample])
        yb, gb = y[idx], groups[idx]
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True,
                                  random_state=int(rng.integers(1e6)))
        scores: dict[str, list[float]] = {n: [] for n in conditions}
        for tr, te in cv.split(np.zeros(len(yb)), yb, gb):
            for name, x in conditions.items():
                xb = x[idx]
                m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
                m.fit(xb[tr], yb[tr])
                scores[name].append(macro_f1(yb[te], m.predict(xb[te])))
        for name in conditions:
            per_cond[name].append(float(np.mean(scores[name])))
        if (b + 1) % 10 == 0:
            print(f"  bootstrap {b + 1}/{BOOTSTRAPS} ({time.perf_counter() - t0:.0f}s)",
                  flush=True)

    report: dict = {"dataset": "Kepler EB morphology", "budgets": list(BUDGETS),
                    "bootstrap_replicates": BOOTSTRAPS, "conditions": {}}
    for name, values in per_cond.items():
        arr = np.asarray(values)
        report["conditions"][name] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
        print(f"{name:10s} {arr.mean():.3f} "
              f"CI [{np.percentile(arr, 2.5):.3f}, {np.percentile(arr, 97.5):.3f}]")
    out = ROOT / "results/phase_budget_sweep.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
