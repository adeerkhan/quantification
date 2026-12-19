#!/usr/bin/env python3
"""Deployability: does the phase repair survive an *estimated* period?

Every phase-selector result so far used the catalog period. A fresh curve from
a new survey has no catalog entry, so the practical question is whether the
repair still works when the period comes from the light curve itself via the
project's alias-aware physical rule (``quantification.period.select``).

Steps: estimate periods for the EB cohort, measure agreement with the catalog,
then run the same star-cluster bootstrap (30 replicates, 10 nodes) with the
phase selector under catalog and estimated periods against uniform.

Usage:  uv run python scripts/phase_estimated_period.py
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

from quantification import period as period_mod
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


def _agree(est: float, true: float) -> tuple[int, int]:
    """(within 5 percent or harmonic, within 1 percent)."""
    if not np.isfinite(est) or est <= 0:
        return 0, 0
    ratio = est / true
    near = min(abs(ratio - m) for m in (1.0, 2.0, 0.5))
    return int(near <= 0.05), int(near <= 0.01)


def feats(t, y, strategy, period):
    idx = select(t, y, K, strategy, period)
    return list(summarize(quantify(t[idx], y[idx])).values())


def main() -> None:
    t0 = time.perf_counter()
    rows = list(csv.DictReader(MANIFEST.open()))
    classes = sorted({r["class"] for r in rows})
    label_of = {c: i for i, c in enumerate(classes)}
    curves = []
    est_agree = []
    for r in rows:
        t, y = _load(r["file"])
        true = float(r["period"])
        est = period_mod.select(t, y)[1]
        est_agree.append(_agree(est, true))
        curves.append((r["name"], label_of[r["class"]], t, y, true, est))
    agree = np.asarray(est_agree)
    y = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    stars = np.unique(groups)
    print(f"{len(curves)} curves, {len(stars)} stars | estimated period within 5% "
          f"(or harmonic): {agree[:, 0].mean():.2f}, within 1%: {agree[:, 1].mean():.2f} "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    conditions = {
        "uniform": np.array([feats(t, yy, "uniform", np.nan) for _, _, t, yy, _, _ in curves]),
        "phase_catalog": np.array([feats(t, yy, "phase", p) for _, _, t, yy, p, _ in curves]),
        "phase_estimated": np.array([feats(t, yy, "phase", pe) for _, _, t, yy, _, pe in curves]),
    }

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

    report: dict = {
        "dataset": "Kepler EB morphology", "budget": K,
        "bootstrap_replicates": BOOTSTRAPS,
        "period_agreement": {"within_5pct_or_harmonic": float(agree[:, 0].mean()),
                             "within_1pct": float(agree[:, 1].mean())},
        "conditions": {},
    }
    for name, values in per_cond.items():
        arr = np.asarray(values)
        report["conditions"][name] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
        print(f"{name:16s} {arr.mean():.3f} "
              f"CI [{np.percentile(arr, 2.5):.3f}, {np.percentile(arr, 97.5):.3f}]")
    out = ROOT / "results/phase_estimated_period.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
