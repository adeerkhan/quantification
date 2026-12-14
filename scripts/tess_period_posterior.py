#!/usr/bin/env python3
"""Probabilistic period selection on real TESS curves.

Instead of a hard rule, each curve gets a posterior over the candidate family
(P, P/2, 2P, daily aliases) from a folded-curve likelihood with a log-uniform
period prior. Reports point accuracy, top-2 coverage, and whether the stated
confidence is calibrated.

Usage:  uv run python scripts/tess_period_posterior.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantification.period import MIN_CYCLES, PMAX_DEFAULT, PMIN_DEFAULT, ls_peak, period_posterior

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 4000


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
    rows = []
    for r in csv.DictReader(MANIFEST.open()):
        if not r.get("period"):
            continue
        catalog = float(r["period"])
        if not np.isfinite(catalog) or catalog <= 0:
            continue
        loaded = _load(Path(r["file"]))
        if loaded is None:
            continue
        t, y = loaded
        if np.nanstd(y) < 1e-4:
            continue
        baseline = float(t.max() - t.min())
        post = period_posterior(t, y)
        p_best, q_best = post[0]
        top2 = [p for p, q in post[:2]]
        p0, _ = ls_peak(t, y)
        rows.append(
            {
                "name": r["name"], "class": r["class"], "gcvs_type": r["gcvs_type"],
                "catalog": catalog,
                "ls": p0,
                "posterior": p_best,
                "prob": q_best,
                "second": post[1][1] if len(post) > 1 else 0.0,
                "top2": top2,
                "top_candidates": [[float(p), float(q)] for p, q in post[:5]],
                "ok_ls": bool(abs(p0 / catalog - 1) < 0.05),
                "ok_post": bool(abs(p_best / catalog - 1) < 0.05),
                "ok_top2": bool(any(abs(p / catalog - 1) < 0.05 for p in top2)),
                "unrecoverable": bool(baseline / catalog < MIN_CYCLES),
                "baseline_days": baseline,
            }
        )

    rec = [x for x in rows if not x["unrecoverable"]]

    def frac(items, key):
        return float(np.mean([x[key] for x in items])) if items else float("nan")

    bins = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]
    calibration = []
    for lo, hi in bins:
        sub = [x for x in rows if lo <= x["prob"] < hi]
        calibration.append(
            {
                "bin": [lo, hi],
                "n": len(sub),
                "accuracy": frac(sub, "ok_post"),
            }
        )

    report = {
        "n_curves": len(rows),
        "n_recoverable": len(rec),
        "search_range_days": [PMIN_DEFAULT, PMAX_DEFAULT],
        "ls_within_5pct": frac(rows, "ok_ls"),
        "posterior_within_5pct": frac(rows, "ok_post"),
        "top2_within_5pct": frac(rows, "ok_top2"),
        "ls_within_5pct_recoverable": frac(rec, "ok_ls"),
        "posterior_within_5pct_recoverable": frac(rec, "ok_post"),
        "top2_within_5pct_recoverable": frac(rec, "ok_top2"),
        "calibration": calibration,
        "rows": rows,
    }
    OUT = ROOT / "results/tess_period_posterior.json"
    OUT.write_text(json.dumps(report, indent=2))

    print(f"{len(rows)} curves ({len(rec)} recoverable)")
    print(f"periodogram peak : {report['ls_within_5pct']:.2f} all | "
          f"{report['ls_within_5pct_recoverable']:.2f} recoverable")
    print(f"posterior argmax : {report['posterior_within_5pct']:.2f} all | "
          f"{report['posterior_within_5pct_recoverable']:.2f} recoverable")
    print(f"posterior top-2  : {report['top2_within_5pct']:.2f} all | "
          f"{report['top2_within_5pct_recoverable']:.2f} recoverable")
    print("calibration (stated confidence -> accuracy):")
    for c in calibration:
        print(f"  {c['bin'][0]:.2f}-{c['bin'][1]:.2f}: n={c['n']:3d} accuracy {c['accuracy']:.2f}"
              if c["n"] else f"  {c['bin'][0]:.2f}-{c['bin'][1]:.2f}: n=  0")
    wrong = [x for x in rows if not x["ok_post"]][:6]
    print("highest-confidence misses:")
    for x in sorted(wrong, key=lambda z: -z["prob"])[:6]:
        print(f"  {x['name']:10s} {x['gcvs_type']:6s} catalog {x['catalog']:8.3f} d | "
              f"posterior {x['posterior']:8.3f} d (p={x['prob']:.2f})")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
