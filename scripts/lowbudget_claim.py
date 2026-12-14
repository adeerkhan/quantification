#!/usr/bin/env python3
"""Statistically powered test of the low-budget claim.

Claim (declared before running):
    On dense real light curves, when only <= 20 turning points per band are
    allowed, turning-point selection beats uniform subsampling at the same
    budget.

Falsifier: the paired star-level bootstrap difference (turning minus uniform)
has a 95% confidence interval containing zero at every budget <= 20, or turning
loses at every budget <= 20.

Protocol: 100 cluster-bootstrap replicates over stars (resample stars with
replacement, keep duplicates in the same fold to avoid leakage), 3-fold grouped
cross-validation inside each replicate, macro F1 difference computed pairwise on
the same folds. No new model families, no tuning: random forest, 26 event
features.

Usage:  uv run python scripts/lowbudget_claim.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from quantification.features import summarize
from quantification.models import macro_f1
from quantification.quantify import quantify
from quantification.selection import select

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 2000
BUDGETS = (10, 20, 40)
BOOTSTRAPS = 100
SEED = 0


def _load(path: Path):
    try:
        data = np.loadtxt(ROOT / path, delimiter=",", skiprows=1)
    except Exception:  # noqa: BLE001
        return None
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > N_MAX:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, N_MAX)).astype(int))
        t, y = t[idx], y[idx]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, y = t[keep], y[keep]
    return (t, y) if t.size > 32 else None


def feats(t, y, k=None, strategy=None):
    if k is not None:
        idx = select(t, y, k, strategy)
        t, y = t[idx], y[idx]
    return list(summarize(quantify(t, y)).values())


def main() -> None:
    t0 = time.perf_counter()
    rows = list(csv.DictReader(MANIFEST.open()))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    kept = {c for c, n in counts.items() if n >= 6}
    rows = [r for r in rows if r["class"] in kept]
    classes = sorted(kept)
    label_of = {c: i for i, c in enumerate(classes)}

    curves = []
    for r in rows:
        loaded = _load(Path(r["file"]))
        if loaded is None:
            continue
        t, y = loaded
        curves.append((r["name"], label_of[r["class"]], t, y))
    y = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    stars = np.unique(groups)

    conditions = {"full": np.array([feats(t, yy) for _, _, t, yy in curves])}
    for k in BUDGETS:
        for s in ("turning", "uniform"):
            conditions[f"{s}_{k}"] = np.array(
                [feats(t, yy, k, s) for _, _, t, yy in curves]
            )
    print(f"{len(curves)} curves, {len(stars)} stars, {len(conditions)} conditions "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    per_cond: dict[str, list[float]] = {name: [] for name in conditions}
    per_budget: dict[int, list[float]] = {k: [] for k in BUDGETS}

    for b in range(BOOTSTRAPS):
        sample = rng.choice(stars, size=stars.size, replace=True)
        idx = np.concatenate([np.where(groups == s)[0] for s in sample])
        yb = y[idx]
        gb = groups[idx]
        n_splits = max(2, min(3, int(np.bincount(yb).min())))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(rng.integers(1e6)))
        fold_scores: dict[str, list[float]] = {name: [] for name in conditions}
        for tr, te in cv.split(np.zeros(len(yb)), yb, gb):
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
        "claim": "at <= 20 turning points per band, turning-point selection beats uniform subsampling",
        "falsifier": "95% CI of paired difference contains zero at every budget <= 20, or turning loses everywhere <= 20",
        "protocol": {"bootstrap_replicates": BOOTSTRAPS, "folds": 3, "n_curves": len(curves),
                     "n_stars": int(stars.size), "seed": SEED},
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
    supports = []
    for k in BUDGETS:
        d = np.asarray(per_budget[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        entry = {
            "mean_difference": float(d.mean()),
            "ci95": [float(lo), float(hi)],
            "win_rate": float((d > 0).mean()),
            "n": int(d.size),
        }
        report["differences"][str(k)] = entry
        if k <= 20 and lo > 0:
            supports.append(k)
        print(f"budget {k:2d}: turning - uniform = {d.mean():+.3f} "
              f"CI [{lo:+.3f}, {hi:+.3f}] win rate {entry['win_rate']:.2f}")
    report["claim_supported"] = bool(len(supports) == len([k for k in BUDGETS if k <= 20]))
    report["supported_budgets"] = supports
    print("full curve reference:", f"{report['conditions']['full']['mean']:.3f}")
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/lowbudget_claim.json").write_text(json.dumps(report, indent=2))
    print(f"claim supported: {report['claim_supported']} | wrote {ROOT / 'results/lowbudget_claim.json'}")


if __name__ == "__main__":
    main()
