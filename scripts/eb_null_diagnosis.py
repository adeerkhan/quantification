#!/usr/bin/env python3
"""Diagnose why turning points plateau on Kepler EB morphology.

Exploratory diagnostic, not a confirmatory claim. Same corpus, classifier and
star-cluster folds as the C1a bootstrap, but 30 replicates and three extra
readouts: per-class F1, feature importances, and eclipse-phase coverage.

``phase`` is a new selector: the most deviant point in each of k equal orbital
phase bins (extrema with guaranteed phase coverage). It tests whether the EB
null is about phase coverage rather than about extrema.

Usage:  uv run python scripts/eb_null_diagnosis.py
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
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from quantification.features import summarize
from quantification.models import macro_f1
from quantification.quantify import quantify
from quantification.selection import select

MANIFEST = ROOT / "data/raw/kepler_eb/manifest.csv"
N_MAX = 2000
BUDGETS = (10, 40)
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


def coverage(t, y, idx, period):
    """Fraction of selected nodes that sit in a dip, and distinct dip phases."""
    lo = np.median(y) - np.std(y)
    dips = idx[y[idx] < lo]
    phase = np.mod(t[dips] - t[0], period) / period
    return len(dips) / len(idx), len(np.unique((phase * 10).astype(int)))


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
    names = ["full"] + [f"{s}_{k}" for k in BUDGETS
                        for s in ("turning", "uniform", "phase")]
    conditions = {"full": np.array([feats(t, yy) for _, _, t, yy, _ in curves])}
    for k in BUDGETS:
        for s in ("turning", "uniform", "phase"):
            conditions[f"{s}_{k}"] = np.array(
                [feats(t, yy, k, s, p) for _, _, t, yy, p in curves]
            )
    print(f"{len(curves)} curves, {len(stars)} stars, {len(names)} conditions "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    cov = {}
    for k in (10, 40):
        for s in ("turning", "uniform", "phase"):
            values = []
            for _, _, t, yy, p in curves:
                idx = select(t, yy, k, s, p)
                a, b = coverage(t, yy, idx, p)
                values.append((a, b))
            arr = np.asarray(values)
            cov[f"{s}_{k}"] = {
                "dip_fraction": float(arr[:, 0].mean()),
                "dip_phase_bins": float(arr[:, 1].mean()),
            }

    rng = np.random.default_rng(SEED)
    per_cond: dict[str, list[float]] = {n: [] for n in names}
    per_class: dict[str, np.ndarray] = {n: np.zeros(len(classes)) for n in names}
    importance = {s: np.zeros(conditions[f"{s}_10"].shape[1])
                  for s in ("turning", "uniform", "phase")}
    for b in range(BOOTSTRAPS):
        sample = rng.choice(stars, size=stars.size, replace=True)
        idx = np.concatenate([np.where(groups == s)[0] for s in sample])
        yb, gb = y[idx], groups[idx]
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True,
                                  random_state=int(rng.integers(1e6)))
        scores: dict[str, list[float]] = {n: [] for n in names}
        class_scores: dict[str, np.ndarray] = {n: np.zeros(len(classes)) for n in names}
        for tr, te in cv.split(np.zeros(len(yb)), yb, gb):
            for name in names:
                x = conditions[name][idx]
                m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
                m.fit(x[tr], yb[tr])
                pred = m.predict(x[te])
                scores[name].append(macro_f1(yb[te], pred))
                class_scores[name] += f1_score(yb[te], pred, average=None,
                                               labels=range(len(classes)))
                if name in importance:
                    importance[name] += m.feature_importances_
        for name in names:
            per_cond[name].append(float(np.mean(scores[name])))
            per_class[name] += class_scores[name] / 3
        if (b + 1) % 10 == 0:
            print(f"  bootstrap {b + 1}/{BOOTSTRAPS} ({time.perf_counter() - t0:.0f}s)",
                  flush=True)

    report: dict = {
        "dataset": "Kepler EB morphology, exploratory diagnostic (30 replicates)",
        "classes": classes,
        "conditions": {},
        "per_class_f1": {},
        "coverage": cov,
        "importance_top": {},
        "paired_differences": {},
    }
    for name in names:
        arr = np.asarray(per_cond[name])
        report["conditions"][name] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
        report["per_class_f1"][name] = {
            c: float(v / BOOTSTRAPS) for c, v in zip(classes, per_class[name])
        }
    for s in ("turning", "uniform", "phase"):
        imp = importance[s] / (BOOTSTRAPS * 3)
        top = np.argsort(-imp)[:8]
        report["importance_top"][s] = [
            {"rank": i + 1, "index": int(j), "importance": round(float(imp[j]), 4)}
            for i, j in enumerate(top)
        ]
    for k in BUDGETS:
        for s in ("uniform", "phase"):
            d = np.asarray(per_cond[f"{s}_{k}"]) - np.asarray(per_cond[f"turning_{k}"])
            report["paired_differences"][f"{s}_minus_turning_{k}"] = {
                "mean": float(d.mean()),
                "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            }
    (ROOT / "results/eb_null_diagnosis.json").write_text(json.dumps(report, indent=2))
    print("macro F1:", {n: round(report["conditions"][n]["mean"], 3) for n in names})
    print("per-class turning_10:", {c: round(v, 3) for c, v in
                                    report["per_class_f1"]["turning_10"].items()})
    print("per-class uniform_10:", {c: round(v, 3) for c, v in
                                    report["per_class_f1"]["uniform_10"].items()})
    print("coverage:", cov)
    print(f"wrote {ROOT / 'results/eb_null_diagnosis.json'} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
