#!/usr/bin/env python3
"""Does the multi-scale persistence graph carry more than single-scale events?

Dense TESS curves, four classes with enough support, grouped cross-validation by
star. Compares three feature sets with the same classifier and split:

* single-scale event features (the existing 26),
* multi-scale persistence-graph features only,
* both concatenated.

Usage:  uv run python scripts/scalegraph_tess.py
"""

from __future__ import annotations

import csv
import json
import re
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
from quantification.scalegraph import scale_features

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 2000
CLASSES = ["Cepheid", "RR Lyrae", "Eclipsing", "Mira", "Delta Sct"]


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


def main() -> None:
    t0 = time.perf_counter()
    with MANIFEST.open() as fh:
        rows = list(csv.DictReader(fh))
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
    print(f"{len(curves)} curves, {len(set(groups))} stars, classes {classes}")

    ev = np.array([list(summarize(quantify(t, yy)).values()) + [float(t.size), 1.0]
                   for _, _, t, yy in curves])
    sg = np.array([scale_features(t, yy) for _, _, t, yy in curves])
    print(f"event features {ev.shape[1]}, scale features {sg.shape[1]} "
          f"({time.perf_counter() - t0:.0f}s)")

    sets = {"events": ev, "scale": sg, "both": np.hstack([ev, sg])}
    report: dict = {"n_curves": len(curves), "n_stars": len(set(groups)),
                    "classes": classes, "results": {}}
    n_splits = max(2, min(4, len(set(groups)), int(np.bincount(y).min())))
    for name, x in sets.items():
        scores = []
        for seed in (0, 1, 2):
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr, te in cv.split(x, y, groups):
                m = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed)
                m.fit(x[tr], y[tr])
                scores.append(macro_f1(y[te], m.predict(x[te])))
        report["results"][name] = {"mean": float(np.mean(scores)), "std": float(np.std(scores))}
        print(f"  {name:7s}: {np.mean(scores):.3f} ± {np.std(scores):.3f}")

    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/scalegraph_tess.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {ROOT / 'results/scalegraph_tess.json'}")


if __name__ == "__main__":
    main()
