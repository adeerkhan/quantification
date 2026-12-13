#!/usr/bin/env python3
"""Harmonic- and alias-aware period selection on real TESS curves.

The baseline check showed structured failures: eclipsing binaries returned at
half the true period, short-period pulsators aliased upward because the search
started at 0.1 d. This applies the two fixes - a wider search and a candidate
family scored by phase dispersion - and reports what improves and what breaks.

Usage:  uv run python scripts/tess_period_improved.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantification.period import MIN_CYCLES, PMAX_DEFAULT, PMIN_DEFAULT, select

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
        p0, psel, _ = select(t, y)
        rows.append(
            {
                "name": r["name"], "class": r["class"], "gcvs_type": r["gcvs_type"],
                "catalog": catalog, "ls": p0, "selected": psel,
                "ratio_ls": p0 / catalog, "ratio_sel": psel / catalog,
                "unrecoverable": bool(baseline / catalog < MIN_CYCLES),
                "baseline_days": baseline, "n": int(t.size),
            }
        )

    def frac(key: str, mask=None) -> float:
        vals = [x for x in rows if mask is None or mask(x)]
        return float(np.mean([abs(x[key] - 1) < 0.05 for x in vals])) if vals else float("nan")

    rec = lambda x: not x["unrecoverable"]
    report = {
        "n_curves": len(rows),
        "search_range_days": [PMIN_DEFAULT, PMAX_DEFAULT],
        "ls_within_5pct": frac("ratio_ls"),
        "selected_within_5pct": frac("ratio_sel"),
        "ls_within_5pct_recoverable": frac("ratio_ls", rec),
        "selected_within_5pct_recoverable": frac("ratio_sel", rec),
        "n_recoverable": sum(1 for x in rows if rec(x)),
        "n_unrecoverable": sum(1 for x in rows if not rec(x)),
        "rows": rows,
    }
    OUT = ROOT / "results/tess_period_improved.json"
    OUT.write_text(json.dumps(report, indent=2))

    by_class: dict[str, list[float]] = {}
    for x in rows:
        by_class.setdefault(x["class"], []).append(abs(x["ratio_sel"] - 1))
    print(f"{len(rows)} curves ({report['n_recoverable']} recoverable, "
          f"{report['n_unrecoverable']} longer than the baseline)")
    print(f"periodogram only   : {report['ls_within_5pct']:.2f} all | "
          f"{report['ls_within_5pct_recoverable']:.2f} recoverable")
    print(f"harmonic+alias fix : {report['selected_within_5pct']:.2f} all | "
          f"{report['selected_within_5pct_recoverable']:.2f} recoverable")
    for cls, errs in sorted(by_class.items()):
        print(f"  {cls:10s} median |selected/catalog - 1| = {np.median(errs):.2f}")
    improved = [x for x in rows if abs(x["ratio_ls"] - 1) >= 0.05 and abs(x["ratio_sel"] - 1) < 0.05]
    worsened = [x for x in rows if abs(x["ratio_ls"] - 1) < 0.05 and abs(x["ratio_sel"] - 1) >= 0.05]
    print(f"fixed {len(improved)} curves, broke {len(worsened)}")
    for x in improved[:8]:
        print(f"  fixed: {x['name']:10s} {x['gcvs_type']:6s} {x['catalog']:.3f} d (was {x['ls']:.3f})")
    for x in worsened[:5]:
        print(f"  broke: {x['name']:10s} {x['gcvs_type']:6s} {x['catalog']:.3f} d (now {x['selected']:.3f})")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
