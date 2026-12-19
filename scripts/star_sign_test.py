#!/usr/bin/env python3
"""Star-level sign test for the TESS low-budget claim (nonparametric check).

The bootstrap CI and the Holm sensitivity check both rely on fold-level means.
This test is different: leave one star out, train on all other stars, score that
star's curves for turning and uniform at 10 nodes, and count how many stars have
turning ahead. A binomial sign test then asks whether the advantage holds across
individual stars rather than only in aggregate folds.

Usage:  uv run python scripts/star_sign_test.py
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

from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import RandomForestClassifier

from quantification.features import summarize
from quantification.quantify import quantify
from quantification.selection import select

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 2000
K = 10
BUDGETS = (10,)
STRATEGIES = ("turning", "uniform")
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


def feats(t, y, strategy):
    idx = select(t, y, K, strategy)
    return list(summarize(quantify(t[idx], y[idx])).values())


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
        loaded = _load(r["file"])
        if loaded is None:
            continue
        t, y = loaded
        curves.append((r["name"], label_of[r["class"]], t, y))
    y = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    stars = np.unique(groups)
    x = {s: np.array([feats(t, yy, s) for _, _, t, yy in curves])
         for s in STRATEGIES}
    print(f"{len(curves)} curves, {len(stars)} stars, {len(classes)} classes "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    per_star = {s: [] for s in STRATEGIES}
    for star in stars:
        te = np.where(groups == star)[0]
        tr = np.where(groups != star)[0]
        if np.unique(y[te]).size < 1:
            continue
        for s in STRATEGIES:
            m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
            m.fit(x[s][tr], y[tr])
            per_star[s].append(float(np.mean(m.predict(x[s][te]) == y[te])))
    a = np.asarray(per_star["turning"])
    b = np.asarray(per_star["uniform"])
    d = a - b
    wins = int((d > 0).sum())
    losses = int((d < 0).sum())
    ties = int((d == 0).sum())
    sign = binomtest(wins, wins + losses, 0.5, alternative="two-sided")
    rank = wilcoxon(d, alternative="two-sided", zero_method="wilcox")

    report = {
        "test": "leave-one-star-out sign test, TESS turning vs uniform at 10 nodes",
        "n_stars": int(stars.size),
        "turning_mean_accuracy": float(a.mean()),
        "uniform_mean_accuracy": float(b.mean()),
        "mean_difference": float(d.mean()),
        "wins": wins, "losses": losses, "ties": ties,
        "sign_test_p": float(sign.pvalue),
        "wilcoxon_p": float(rank.pvalue),
    }
    out = ROOT / "results/star_sign_test.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"turning {a.mean():.3f} vs uniform {b.mean():.3f}, "
          f"diff {d.mean():+.3f}; wins {wins}, losses {losses}, ties {ties}")
    print(f"sign p {sign.pvalue:.3g}, Wilcoxon p {rank.pvalue:.3g} | wrote {out}")


if __name__ == "__main__":
    main()
