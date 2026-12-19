#!/usr/bin/env python3
"""Intervention audit on the EB cohort: does the model use the eclipses?

H3 asks whether interventions change predictions in the direction physics
predicts. With catalog periods we can delete a specific orbital-phase window
and re-score: for morphology classification, removing the primary eclipse
should hurt more than removing the secondary, and both should hurt more than
deleting a matched random window.

Protocol: train on 70% of stars (full curves), then score held-out stars under
four conditions - untouched, primary-eclipse window deleted, secondary window
deleted, and a random window with the same number of samples deleted. Features
use the phase selector at 10 nodes with the catalog period, so the audit is
about the same pipeline as the C15 result. Single split, 3 seeds.

Usage:  uv run python scripts/eb_intervention_audit.py
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

from quantification.features import summarize
from quantification.models import macro_f1
from quantification.quantify import quantify
from quantification.selection import select

MANIFEST = ROOT / "data/raw/kepler_eb/manifest.csv"
N_MAX = 2000
K = 10
SEEDS = (0, 1, 2)
WINDOW = 0.05  # half-width in phase for the eclipse windows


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


def _phase(t, period):
    return np.mod(t - t[0], period) / period


def _drop_window(t, y, period, centre, n_drop, rng):
    phase = _phase(t, period)
    dist = np.minimum(np.abs(phase - centre), 1.0 - np.abs(phase - centre))
    order = np.argsort(dist)
    drop = order[:n_drop] if n_drop else order[:0]
    keep = np.ones(t.size, dtype=bool)
    keep[drop] = False
    return t[keep], y[keep]


def _drop_random(t, y, n_drop, rng):
    if n_drop >= t.size:
        return t, y
    start = int(rng.integers(0, t.size - n_drop))
    keep = np.ones(t.size, dtype=bool)
    keep[start:start + n_drop] = False
    return t[keep], y[keep]


def feats(t, y, period):
    idx = select(t, y, K, "phase", period)
    return list(summarize(quantify(t[idx], y[idx])).values())


def main() -> None:
    rows = list(csv.DictReader(MANIFEST.open()))
    classes = sorted({r["class"] for r in rows})
    label_of = {c: i for i, c in enumerate(classes)}
    curves = []
    for r in rows:
        t, y = _load(r["file"])
        curves.append((r["name"], label_of[r["class"]], t, y, float(r["period"])))
    y = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    x_full = np.array([feats(t, yy, p) for _, _, t, yy, p in curves])

    conditions = ("untouched", "delete_primary", "delete_secondary", "delete_random")
    report: dict = {"dataset": "Kepler EB morphology", "seeds": list(SEEDS),
                    "window_half_width_phase": WINDOW, "conditions": {}}
    scores = {c: [] for c in conditions}
    per_class = {c: np.zeros(len(classes)) for c in conditions}
    for seed in SEEDS:
        split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        tr, te = next(split.split(x_full, y, groups))
        model = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
        model.fit(x_full[tr], y[tr])
        rng = np.random.default_rng(seed)
        for cond in conditions:
            if cond == "untouched":
                x = x_full[te]
            else:
                rows_feat = []
                for i in te:
                    _, _, t, yy, p = curves[i]
                    n_turn = select(t, yy, K, "phase", p).size
                    if cond == "delete_primary":
                        tt, yt = _drop_window(t, yy, p, 0.0, n_turn, rng)
                    elif cond == "delete_secondary":
                        tt, yt = _drop_window(t, yy, p, 0.5, n_turn, rng)
                    else:
                        tt, yt = _drop_random(t, yy, n_turn, rng)
                    rows_feat.append(feats(tt, yt, p))
                x = np.array(rows_feat)
            pred = model.predict(x)
            scores[cond].append(macro_f1(y[te], pred))
            from sklearn.metrics import f1_score
            per_class[cond] += f1_score(y[te], pred, average=None,
                                       labels=range(len(classes))) / len(SEEDS)
    base = float(np.mean(scores["untouched"]))
    for cond in conditions:
        mean = float(np.mean(scores[cond]))
        report["conditions"][cond] = {
            "mean": mean,
            "sd": float(np.std(scores[cond])),
            "drop_vs_untouched": base - mean,
        }
        print(f"{cond:18s} {mean:.3f} ± {np.std(scores[cond]):.3f}  "
              f"drop {base - mean:+.3f}")
    report["per_class_f1"] = {
        cond: {c: float(v) for c, v in zip(classes, per_class[cond])}
        for cond in conditions
    }
    print("per-class untouched:", {c: round(v, 3) for c, v in
                                   report["per_class_f1"]["untouched"].items()})
    print("per-class primary deleted:", {c: round(v, 3) for c, v in
                                         report["per_class_f1"]["delete_primary"].items()})
    out = ROOT / "results/eb_intervention_audit.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
