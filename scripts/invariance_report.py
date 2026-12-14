#!/usr/bin/env python3
"""Run the invariance gate on every representation in the project.

Reports, per feature set and per physical symmetry, the worst relative deviation
and whether it passes. A representation that fails a symmetry is measuring the
observation rather than the object.

Usage:  uv run python scripts/invariance_report.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantification.features import FEATURE_NAMES, bin_features, summarize
from quantification.invariance import check_invariance
from quantification.quantify import quantify
from quantification.scalegraph import SCALES_DAYS, scale_features

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_CURVES = 10
N_MAX = 1200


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
    return (t, y) if t.size > 64 else None


def main() -> None:
    rows = list(csv.DictReader(MANIFEST.open()))
    curves = []
    for r in rows:
        if len(curves) >= N_CURVES:
            break
        loaded = _load(Path(r["file"]))
        if loaded:
            curves.append(loaded)
    print(f"{len(curves)} real TESS curves")

    sets = {
        "event features (26)": lambda t, y: list(summarize(quantify(t, y)).values()),
        "multi-scale graph (23)": lambda t, y: scale_features(t, y),
        "dense bins (66)": lambda t, y: list(bin_features(quantify(t, y))),
    }
    report = {"n_curves": len(curves), "sets": {}}
    for name, fn in sets.items():
        rep = check_invariance(fn, curves, name=name)
        report["sets"][name] = {
            "status": rep.summary(),
            "per_transform": rep.per_transform,
        }
        print(f"\n{name}: {rep.summary()}")
        for k, v in rep.per_transform.items():
            flag = "ok  " if v["passed"] else "FAIL"
            print(f"  {flag} {k:24s} worst {v['worst_relative_deviation']:.3g} "
                  f"(tol {v['tolerance']:g})")

    report["scale_days"] = list(SCALES_DAYS)
    report["feature_count"] = len(FEATURE_NAMES)
    OUT = ROOT / "results/invariance_report.json"
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
