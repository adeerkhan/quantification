#!/usr/bin/env python3
"""Phase coverage of the selectors across surveys - the mechanism, measured.

The EB repair showed the Kepler failure is phase coverage: prominence-ranked
extrema cluster dips into ~1.65 orbital phases. If coverage explains when the
plain turning selector wins, TESS turning points (where turning beats uniform)
should cover many more phases than Kepler EB turning points (where it loses).
This script measures, per curve with a known period, how many of 10 equal phase
bins the selected nodes occupy, for turning and uniform at 10 nodes.

Phase bins use each survey's own catalog period; TESS curves span the fixed
150-day window and many variable periods, Kepler EB curves span quarters of an
eclipse-dominated orbit.

Usage:  uv run python scripts/phase_coverage_surveys.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantification.selection import select

N_MAX = 2000
K = 10
BINS = 10
MANIFESTS = {
    "TESS": ROOT / "data/raw/tess/manifest.csv",
    "Kepler EB": ROOT / "data/raw/kepler_eb/manifest.csv",
}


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


def _period(row: dict) -> float:
    try:
        p = float(row.get("period", "nan"))
    except (TypeError, ValueError):
        return float("nan")
    return p if np.isfinite(p) and p > 0 else float("nan")


def coverage(t, y, idx, period) -> int:
    phase = np.mod(t[idx] - t[0], period) / period
    return int(np.unique(np.minimum((phase * BINS).astype(int), BINS - 1)).size)


def dip_coverage(t, y, idx, period) -> tuple[float, int]:
    """Fraction of nodes in dips, and distinct phase bins those dips occupy."""
    lo = np.median(y) - np.std(y)
    dips = idx[y[idx] < lo]
    phase = np.mod(t[dips] - t[0], period) / period
    return len(dips) / max(len(idx), 1), int(np.unique((phase * BINS).astype(int)).size)


def main() -> None:
    report: dict = {}
    for survey, manifest in MANIFESTS.items():
        if not manifest.exists():
            continue
        rows = list(csv.DictReader(manifest.open()))
        per = {"turning": [], "uniform": [], "turning_dip_frac": [],
               "turning_dip_bins": [], "phase_dip_bins": []}
        for r in rows:
            period = _period(r)
            if not np.isfinite(period):
                continue
            loaded = _load(r["file"])
            if loaded is None:
                continue
            t, y = loaded
            idx_t = select(t, y, K, "turning")
            per["turning"].append(coverage(t, y, idx_t, period))
            per["uniform"].append(coverage(t, y, select(t, y, K, "uniform"), period))
            frac, bins = dip_coverage(t, y, idx_t, period)
            per["turning_dip_frac"].append(frac)
            per["turning_dip_bins"].append(bins)
            per["phase_dip_bins"].append(
                dip_coverage(t, y, select(t, y, K, "phase", period), period)[1]
            )
        entry = {k: {"mean": float(np.mean(v)), "n_curves": len(v)}
                 for k, v in per.items()}
        report[survey] = entry
        print(f"{survey:10s} n={entry['turning']['n_curves']:4d}  "
              f"all-node bins: turning {entry['turning']['mean']:.2f}, "
              f"uniform {entry['uniform']['mean']:.2f} | "
              f"turning dips {entry['turning_dip_frac']['mean']:.2f} of nodes in "
              f"{entry['turning_dip_bins']['mean']:.2f} bins "
              f"(phase selector: {entry['phase_dip_bins']['mean']:.2f})")
    out = ROOT / "results/phase_coverage_surveys.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
