#!/usr/bin/env python3
"""Paired intervention audit on the EB cohort: does the model use the eclipses?

H3 asks whether interventions change predictions in the direction physics
predicts. With catalog periods we can delete a specific orbital-phase window
and re-score. The first version compared seed-level macro F1 means and was
suggestive only; this version pairs within curve: for every held-out curve we
record the predicted probability of its true class under four conditions, then
bootstrap per-curve deltas over stars. Pairing removes the between-curve
variance that swamped the effect.

Conditions: untouched, primary-eclipse window deleted, secondary window
deleted, and a random window with the same number of samples deleted. Features
use the phase selector at 10 nodes with the catalog period.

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
BOOTSTRAPS = 2000
CONDITIONS = ("untouched", "delete_primary", "delete_secondary", "delete_random")
WINDOW = 0.05  # phase half-width: every sample within +/-0.05 of the centre
# the first version deleted only the ~10 selected samples, too weak to be a
# real intervention; this version deletes the whole phase window and matches
# the random control to its sample count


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


def _drop_window(t, y, period, centre, half_width):
    """Delete the phase window, never more than half the samples.

    Short curves can span less than one orbit, so the whole curve may sit
    inside the window; in that case the samples nearest the centre are
    deleted down to a floor of half.
    """
    phase = np.mod(t - t[0], period) / period
    dist = np.minimum(np.abs(phase - centre), 1.0 - np.abs(phase - centre))
    keep = dist > half_width
    floor = max(32, t.size // 2)
    if keep.sum() < floor:
        keep = np.ones(t.size, dtype=bool)
        keep[np.argsort(dist)[: t.size - floor]] = False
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

    # per curve: mean over seeds of P(true class) under each condition
    prob = {c: np.full(len(curves), np.nan) for c in CONDITIONS}
    prob_seen = np.zeros(len(curves))
    f1 = {c: [] for c in CONDITIONS}
    for seed in SEEDS:
        split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        tr, te = next(split.split(x_full, y, groups))
        model = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
        model.fit(x_full[tr], y[tr])
        rng = np.random.default_rng(seed)
        preds = {}
        for cond in CONDITIONS:
            if cond == "untouched":
                x = x_full[te]
            else:
                rows_feat = []
                for i in te:
                    _, _, t, yy, p = curves[i]
                    if cond == "delete_primary":
                        tt, yt = _drop_window(t, yy, p, 0.0, WINDOW)
                    elif cond == "delete_secondary":
                        tt, yt = _drop_window(t, yy, p, 0.5, WINDOW)
                    else:
                        # match the random control to the primary window's count
                        n_drop = t.size - _drop_window(t, yy, p, 0.0, WINDOW)[0].size
                        tt, yt = _drop_random(t, yy, n_drop, rng)
                    rows_feat.append(feats(tt, yt, p))
                x = np.array(rows_feat)
            pr = model.predict_proba(x)
            preds[cond] = pr.argmax(axis=1)
            f1[cond].append(macro_f1(y[te], preds[cond]))
            true_p = pr[np.arange(len(te)), y[te]]
            for cond_x, i in zip(true_p, te):
                if np.isnan(prob[cond][i]):
                    prob[cond][i] = cond_x
                else:
                    prob[cond][i] = (prob[cond][i] * prob_seen[i] + cond_x) / (prob_seen[i] + 1)
            prob_seen[te] += 1

    base_f1 = float(np.mean(f1["untouched"]))
    report: dict = {
        "dataset": "Kepler EB morphology",
        "seeds": list(SEEDS),
        "n_scored_curves": int(np.isfinite(prob["untouched"]).sum()),
        "seed_level_macro_f1": {
            c: {"mean": float(np.mean(f1[c])), "sd": float(np.std(f1[c])),
                "drop_vs_untouched": base_f1 - float(np.mean(f1[c]))}
            for c in CONDITIONS
        },
        "paired": {},
    }
    print(f"seed-level F1: untouched {base_f1:.3f}")

    ok = np.isfinite(prob["untouched"])
    rng = np.random.default_rng(0)
    stars = np.unique(groups)
    for cond in CONDITIONS[1:]:
        d = prob["untouched"] - prob[cond]
        keep = ok & np.isfinite(d)
        per_star = {}
        for s in stars:
            m = keep & (groups == s)
            if m.any():
                per_star[s] = float(d[m].mean())
        keys = np.array(list(per_star))
        vals = np.array([per_star[k] for k in keys])
        boot = np.array([
            vals[rng.integers(0, vals.size, size=vals.size)].mean()
            for _ in range(BOOTSTRAPS)
        ])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        report["paired"][cond] = {
            "mean_delta_prob_true_class": float(vals.mean()),
            "ci95": [float(lo), float(hi)],
            "n_stars": int(keys.size),
            "frac_stars_worse": float((vals > 0).mean()),
        }
        print(f"{cond:18s} paired drop in P(true) = {vals.mean():+.4f} "
              f"CI [{lo:+.4f}, {hi:+.4f}]  stars worse {np.mean(vals > 0):.2f}")

    out = ROOT / "results/eb_intervention_audit.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
