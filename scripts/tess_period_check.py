#!/usr/bin/env python3
"""Real-data check: does the pipeline recover catalogued periods from TESS?

The simulated period task may be too clean. On real TESS sectors the baseline is
~27 days, sampling is irregular, and GCVS periods span three orders of magnitude,
so aliasing and harmonics should appear. For every curve with a catalogued period
we compute the Lomb-Scargle period and compare, reporting gross agreement,
harmonic ratio, and the failures by class.

Usage:  uv run python scripts/tess_period_check.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astropy.timeseries import LombScargle

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 4000
PMIN, PMAX = 0.1, 30.0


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
    return t[keep], y[keep]


def ls_period(t: np.ndarray, y: np.ndarray) -> float:
    freq = np.linspace(1.0 / PMAX, 1.0 / PMIN, 20000)
    power = LombScargle(t, y).power(freq, normalization="standard")
    return float(1.0 / freq[int(np.argmax(power))])


def main() -> None:
    rows = [r for r in csv.DictReader(MANIFEST.open()) if r.get("period")]
    results = []
    for r in rows:
        catalog = float(r["period"])
        if not np.isfinite(catalog) or catalog <= 0:
            continue
        loaded = _load(Path(r["file"]))
        if loaded is None:
            continue
        t, y = loaded
        # amplitude check: skip featureless curves where no period is measurable
        if np.nanstd(y) < 1e-4:
            continue
        found = ls_period(t, y)
        ratio = found / catalog
        results.append(
            {
                "name": r["name"],
                "class": r["class"],
                "gcvs_type": r["gcvs_type"],
                "catalog": catalog,
                "found": found,
                "ratio": ratio,
                "baseline_days": float(t.max() - t.min()),
                "n": int(t.size),
            }
        )

    def within(frac: float) -> int:
        return sum(1 for x in results if abs(x["ratio"] / frac - 1.0) < 0.05)

    summary = {
        "n_curves": len(results),
        "frac_within_5pct_direct": float(np.mean([abs(x["ratio"] - 1) < 0.05 for x in results])),
        "frac_at_harmonic": float(
            np.mean(
                [
                    any(abs(x["ratio"] * h - 1) < 0.05 for h in (0.5, 2.0, 1 / 3, 3.0))
                    for x in results
                ]
            )
        ),
        "median_abs_log_ratio": float(np.median([abs(np.log(x["ratio"])) for x in results])),
        "n_short_period": sum(1 for x in results if x["catalog"] < 15),
        "frac_within_5pct_short": float(
            np.mean([abs(x["ratio"] - 1) < 0.05 for x in results if x["catalog"] < 15])
        ) if any(x["catalog"] < 15 for x in results) else float("nan"),
        "results": results,
    }
    (ROOT / "results/tess_period_check.json").write_text(json.dumps(summary, indent=2))

    by_class: dict[str, list[float]] = {}
    for x in results:
        by_class.setdefault(x["class"], []).append(abs(x["ratio"] - 1))
    print(f"{len(results)} curves with a catalogued period")
    print(f"direct within 5%: {summary['frac_within_5pct_direct']:.2f}")
    print(f"within 5% of a harmonic: {summary['frac_at_harmonic']:.2f}")
    print(f"short-period (P<15 d), direct within 5%: {summary['frac_within_5pct_short']:.2f} "
          f"of {summary['n_short_period']}")
    for cls, errs in sorted(by_class.items()):
        print(f"  {cls:10s} n={len(errs):2d} median |found/catalog - 1| = {np.median(errs):.2f}")
    worst = sorted(results, key=lambda x: -abs(np.log(x["ratio"])))[:6]
    print("worst misses:")
    for x in worst:
        print(f"  {x['name']:10s} {x['gcvs_type']:8s} catalog {x['catalog']:8.3f} d -> found {x['found']:8.3f} d")
    print(f"wrote {ROOT / 'results/tess_period_check.json'}")


if __name__ == "__main__":
    main()
