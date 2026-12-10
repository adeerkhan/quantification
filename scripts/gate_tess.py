#!/usr/bin/env python3
"""Matched-budget gate on dense real TESS light curves.

Each GCVS star contributes one curve per sector, decimated to 2000 points.
Folds are grouped by star so no star leaks between train and test. The question
is the same as on PLAsTiCC and on dense synthetic curves: at a matched node cap,
which points should the graph keep?

Usage:  uv run python scripts/gate_tess.py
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

from quantification.features import bin_features, summarize
from quantification.models import macro_f1
from quantification.quantify import quantify
from quantification.selection import STRATEGIES, select

BUDGETS = (10, 20, 40, 80, 160)
SEEDS = (0, 1, 2)
N_MAX = 2000
MANIFEST = ROOT / "data/raw/tess/manifest.csv"


def _model(seed: int) -> RandomForestClassifier:
    """Small-data model: the GBDT recipe needs hundreds of objects and
    collapses to a constant on the ~30 TESS curves."""
    return RandomForestClassifier(n_estimators=400, random_state=seed)


def _load(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        data = np.loadtxt(ROOT / path, delimiter=",", skiprows=1)
    except Exception:  # noqa: BLE001 - one bad file must not kill the run
        print(f"  skipping unreadable {path}")
        return None
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > N_MAX:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, N_MAX)).astype(int))
        t, y = t[idx], y[idx]
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], y[keep]


def _features(t: np.ndarray, y: np.ndarray, k: int | None, strategy: str | None) -> list[float]:
    if k is not None and strategy is not None:
        idx = select(t, y, k, strategy)
        t, y = t[idx], y[idx]
    return list(summarize(quantify(t, y)).values())


def _evaluate(x: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    n_groups = np.unique(groups).size
    min_class = int(np.bincount(labels).min())
    n_splits = max(2, min(4, n_groups, min_class))
    scores = []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, te in cv.split(x, labels, groups):
            model = _model(seed).fit(x[tr], labels[tr])
            scores.append(macro_f1(labels[te], model.predict(x[te])))
    return float(np.mean(scores)), float(np.std(scores))


def main() -> None:
    t0 = time.perf_counter()
    with MANIFEST.open() as fh:
        rows = list(csv.DictReader(fh))
    # classes with too few curves cannot be scored under grouped CV
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    kept = {c for c, n in counts.items() if n >= 3}
    rows = [r for r in rows if r["class"] in kept]
    classes = sorted(kept)
    label_of = {c: i for i, c in enumerate(classes)}
    print("dropped classes:", {c: n for c, n in counts.items() if c not in kept})

    curves = []
    for r in rows:
        loaded = _load(Path(r["file"]))
        if loaded is None:
            continue
        t, y = loaded
        curves.append((r["name"], label_of[r["class"]], t, y))
    labels = np.array([c[1] for c in curves])
    groups = np.array([c[0] for c in curves])
    print(f"{len(curves)} curves, {len(set(groups))} stars, classes {classes}")

    report: dict = {
        "budgets": list(BUDGETS),
        "strategies": list(STRATEGIES),
        "classes": classes,
        "n_curves": len(curves),
        "n_stars": len(set(groups)),
        "macro_f1": {},
        "mean_nodes": {},
        "references": {},
    }
    for name, fn in (
        ("event_all", lambda t, y: _features(t, y, None, None)),
        ("binned_all", lambda t, y: list(bin_features(quantify(t, y)))),
    ):
        x = np.array([fn(c[2], c[3]) for c in curves])
        m, sd = _evaluate(x, labels, groups)
        report["references"][name] = {"mean": m, "std": sd}
        print(f"  {name}: {m:.3f} ± {sd:.3f}")

    for k in BUDGETS:
        report["macro_f1"][str(k)] = {}
        report["mean_nodes"][str(k)] = {}
        for s in STRATEGIES:
            x = np.array([_features(c[2], c[3], k, s) for c in curves])
            m, sd = _evaluate(x, labels, groups)
            used = float(np.mean([select(c[2], c[3], k, s).size for c in curves]))
            report["macro_f1"][str(k)][s] = {"mean": m, "std": sd}
            report["mean_nodes"][str(k)][s] = {"mean": used}
            print(f"  budget {k:3d} {s:8s}: {m:.3f} ± {sd:.3f}  ({used:.1f} nodes)")

    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/tess_gate.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {ROOT / 'results/tess_gate.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
