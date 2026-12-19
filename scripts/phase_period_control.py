#!/usr/bin/env python3
"""Control: is the phase repair's gain from real orbital alignment?

If the phase selector only helps because it spreads points evenly, then giving
it a *shuffled* period (each star's period borrowed from another star) should
keep the gain. If the gain comes from true orbital phase structure, the shuffled
control should fall back toward uniform.

Same corpus, classifier, star-cluster bootstrap and folds as the C15
confirmation; only the period assignment changes, 30 replicates for speed.

Usage:  uv run python scripts/phase_period_control.py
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
K = 10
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


def feats(t, y, strategy, period):
    idx = select(t, y, K, strategy, period)
    return list(summarize(quantify(t[idx], y[idx])).values())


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

    rng = np.random.default_rng(SEED)
    periods = np.array([c[4] for c in curves])
    shuffled = rng.permutation(periods)
    conditions = {
        "uniform": np.array([feats(t, yy, "uniform", np.nan) for _, _, t, yy, _ in curves]),
        "phase_true": np.array([feats(t, yy, "phase", p) for _, _, t, yy, p in curves]),
        "phase_shuffled": np.array(
            [feats(t, yy, "phase", p) for (_, _, t, yy, _), p in zip(curves, shuffled)]
        ),
    }
    print(f"{len(curves)} curves, {len(stars)} stars ({time.perf_counter() - t0:.0f}s)",
          flush=True)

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

    report: dict = {"dataset": "Kepler EB morphology", "budget": K,
                    "bootstrap_replicates": BOOTSTRAPS, "conditions": {}}
    for name, values in per_cond.items():
        arr = np.asarray(values)
        report["conditions"][name] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
        print(f"{name:14s} {arr.mean():.3f} "
              f"CI [{np.percentile(arr, 2.5):.3f}, {np.percentile(arr, 97.5):.3f}]")
    out = ROOT / "results/phase_period_control.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
