#!/usr/bin/env python3
"""Physical-invariance gate for the phase-spread selector (C12 requirement).

Under time dilation/compression/shift and affine amplitude changes, the catalog
period transforms with the data, so the same ten indices must be selected. Under
decimation and point repetition the indices cannot be identical, but the orbital
phase coverage must be preserved.

Usage:  uv run python scripts/phase_invariance.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantification.selection import phase_select

MANIFEST = ROOT / "data/raw/kepler_eb/manifest.csv"
K = 10
BINS = 10


def _load(path: str):
    data = np.loadtxt(ROOT / path, delimiter=",", skiprows=1)
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > 2000:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, 2000)).astype(int))
        t, y = t[idx], y[idx]
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], y[keep]


def _bins(t, y, period, idx):
    phase = np.mod(t[idx] - t[0], period) / period
    return int(np.unique(np.minimum((phase * BINS).astype(int), BINS - 1)).size)


def main() -> None:
    rows = list(csv.DictReader(MANIFEST.open()))
    curves = []
    for r in rows[:200]:
        t, y = _load(r["file"])
        period = float(r["period"])
        if np.isfinite(period) and period > 0 and t.size > 64:
            curves.append((t, y, period))

    exact = {
        "time_dilation_x2": lambda t, y, p: (t * 2.0, y, p * 2.0),
        "time_compression_x0.37": lambda t, y, p: (t * 0.37, y, p * 0.37),
        "time_shift_+137d": lambda t, y, p: (t + 137.0, y, p),
        "amplitude_1000x+50": lambda t, y, p: (t, 1000.0 * y + 50.0, p),
        "amplitude_0.001x": lambda t, y, p: (t, 0.001 * y, p),
    }
    coverage = {
        "decimate_every_2nd": lambda t, y, p: (t[::2], y[::2], p),
        "repeat_each_point": lambda t, y, p: (np.repeat(t, 2), np.repeat(y, 2), p),
    }

    report: dict = {"n_curves": len(curves), "k": K, "exact": {}, "coverage": {}}
    for name, tr in exact.items():
        same = []
        for t, y, p in curves:
            a = phase_select(t, y, K, p)
            tt, yy, pp = tr(t, y, p)
            b = phase_select(tt, yy, K, pp)
            same.append(int(np.array_equal(a, b)))
        rate = float(np.mean(same))
        report["exact"][name] = {"identical_index_rate": rate, "passed": rate == 1.0}
        print(f"{name:24s} identical {rate:.3f}  {'PASS' if rate == 1.0 else 'FAIL'}")

    for name, tr in coverage.items():
        diffs = []
        for t, y, p in curves:
            a = phase_select(t, y, K, p)
            tt, yy, pp = tr(t, y, p)
            b = phase_select(tt, yy, K, pp)
            diffs.append(abs(_bins(t, y, p, a) - _bins(tt, yy, pp, b)))
        worst = int(np.max(diffs))
        passed = worst <= 1
        report["coverage"][name] = {
            "worst_bin_count_change": worst, "tolerance": 1, "passed": passed
        }
        print(f"{name:24s} worst bins {worst}  {'PASS' if passed else 'FAIL'}")

    report["passed"] = all(v["passed"] for group in ("exact", "coverage")
                           for v in report[group].values())
    out = ROOT / "results/phase_invariance.json"
    out.write_text(json.dumps(report, indent=2))
    print("gate:", "PASS" if report["passed"] else "FAIL", "| wrote", out)


if __name__ == "__main__":
    main()
