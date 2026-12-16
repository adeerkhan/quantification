#!/usr/bin/env python3
"""Independent-survey test of the post-hoc phase-spread repair (C15).

Same claim, falsifier, classifier, star-cluster bootstrap and folds as the TESS
C1a run; the only change is that phase-spread extrema are a condition. TESS is a
different survey from the Kepler EB cohort on which the hypothesis was found,
but the hypothesis itself is still post-hoc, so this is an independent
*dataset*, not an independent *pre-registered* test.

Usage:  uv run python scripts/lowbudget_claim_tess_phase.py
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

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 2000
BUDGETS = (10, 20)
SELECTORS = ("turning", "uniform", "phase")
BOOTSTRAPS = 100
SEED = 0


def _load(path: str):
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


def feats(t, y, k=None, strategy=None, period=None):
    if k is not None:
        idx = select(t, y, k, strategy, period)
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
        try:
            period = float(r["period"])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(period) or period <= 0:
            continue
        loaded = _load(r["file"])
        if loaded is None:
            continue
        t, y = loaded
        curves.append((r["name"], label_of[r["class"]], t, y, period))
    y = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    stars = np.unique(groups)

    names = ["full"] + [f"{s}_{k}" for k in BUDGETS for s in SELECTORS]
    conditions = {"full": np.array([feats(t, yy) for _, _, t, yy, _ in curves])}
    for k in BUDGETS:
        for s in SELECTORS:
            conditions[f"{s}_{k}"] = np.array(
                [feats(t, yy, k, s, p) for _, _, t, yy, p in curves]
            )
    print(f"{len(curves)} curves, {len(stars)} stars, {len(names)} conditions "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    per_cond: dict[str, list[float]] = {n: [] for n in names}
    pairs: dict[str, list[float]] = {
        f"{a}_minus_{b}_{k}": [] for k in BUDGETS
        for a, b in (("phase", "uniform"), ("phase", "turning"),
                     ("turning", "uniform"))
    }
    for b in range(BOOTSTRAPS):
        sample = rng.choice(stars, size=stars.size, replace=True)
        idx = np.concatenate([np.where(groups == s)[0] for s in sample])
        yb, gb = y[idx], groups[idx]
        n_splits = max(2, min(3, int(np.bincount(yb).min())))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                  random_state=int(rng.integers(1e6)))
        scores: dict[str, list[float]] = {n: [] for n in names}
        for tr, te in cv.split(np.zeros(len(yb)), yb, gb):
            for name in names:
                x = conditions[name][idx]
                m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
                m.fit(x[tr], yb[tr])
                scores[name].append(macro_f1(yb[te], m.predict(x[te])))
        for name in names:
            per_cond[name].append(float(np.mean(scores[name])))
        for k in BUDGETS:
            for a, bname in (("phase", "uniform"), ("phase", "turning"),
                             ("turning", "uniform")):
                pairs[f"{a}_minus_{bname}_{k}"].append(
                    per_cond[f"{a}_{k}"][-1] - per_cond[f"{bname}_{k}"][-1]
                )
        if (b + 1) % 20 == 0:
            print(f"  bootstrap {b + 1}/{BOOTSTRAPS} ({time.perf_counter() - t0:.0f}s)",
                  flush=True)

    report: dict = {
        "claim": "phase-spread extrema beat uniform sampling on real TESS light (independent survey for C15)",
        "status": "post-hoc hypothesis, independent dataset",
        "falsifier": "95% CI of the paired phase-minus-uniform difference contains zero at budget 10",
        "protocol": {"bootstrap_replicates": BOOTSTRAPS, "folds": 3,
                     "n_curves": len(curves), "n_stars": int(stars.size), "seed": SEED},
        "conditions": {}, "differences": {},
    }
    for name, values in per_cond.items():
        arr = np.asarray(values)
        report["conditions"][name] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    for key, values in pairs.items():
        arr = np.asarray(values)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        report["differences"][key] = {
            "mean_difference": float(arr.mean()),
            "ci95": [float(lo), float(hi)],
            "win_rate": float((arr > 0).mean()),
        }
    for k in BUDGETS:
        d = report["differences"][f"phase_minus_uniform_{k}"]
        print(f"budget {k:2d}: phase - uniform = {d['mean_difference']:+.3f} "
              f"CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] "
              f"win rate {d['win_rate']:.2f}")
    report["claim_supported"] = bool(
        report["differences"]["phase_minus_uniform_10"]["ci95"][0] > 0
    )
    report["runtime_s"] = time.perf_counter() - t0
    out = ROOT / "results/lowbudget_claim_tess_phase.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"full curve: {report['conditions']['full']['mean']:.3f} | "
          f"claim supported: {report['claim_supported']} | wrote {out}")


if __name__ == "__main__":
    main()
