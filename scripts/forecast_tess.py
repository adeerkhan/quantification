#!/usr/bin/env python3
"""Forecast the next turning point on dense TESS light curves.

The PLAsTiCC version has one sample per band per cut; dense TESS curves allow
several cuts per curve (30-70% of the sector span), each producing a "next
turning point after the last observed sample" sample. Folds are grouped by
star. Same targets and baselines as ``forecast_next.py``: time gap, amplitude
change, kind.

Usage:  uv run python scripts/forecast_tess.py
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
sys.path.insert(0, str(ROOT / "scripts"))

from sklearn.model_selection import StratifiedGroupKFold

from forecast_next import KIND_COL, INTERVAL_COL, samples_for_curve
from quantification.models import make_model, make_regressor

MANIFEST = ROOT / "data/raw/tess/manifest.csv"
N_MAX = 2000
CUT_FRACS = (0.3, 0.4, 0.5, 0.6, 0.7)
SEEDS = (0, 1, 2)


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


def main() -> None:
    t0 = time.perf_counter()
    with MANIFEST.open() as fh:
        rows = list(csv.DictReader(fh))

    samples: dict[str, list] = {str(f): [] for f in CUT_FRACS}
    for r in rows:
        loaded = _load(Path(r["file"]))
        if loaded is None:
            continue
        t, y = loaded
        lo, hi = float(t.min()), float(t.max())
        for frac in CUT_FRACS:
            s = samples_for_curve(t, y, lo + frac * (hi - lo))
            if s is not None:
                samples[str(frac)].append((r["name"], *s))
    print(f"{sum(len(v) for v in samples.values())} samples over {len(CUT_FRACS)} cuts")

    report: dict = {"cut_fractions": list(CUT_FRACS), "seeds": list(SEEDS), "per_cut": {}}
    for frac in CUT_FRACS:
        items = samples[str(frac)]
        x = np.asarray([i[1] for i in items], dtype=float)
        groups = np.asarray([i[0] for i in items])
        dt = np.asarray([i[2] for i in items])
        dy = np.asarray([i[3] for i in items])
        kind = np.asarray([i[4] for i in items])
        n_stars = len(set(groups.tolist()))
        n_splits = max(2, min(4, n_stars))
        out: dict[str, list[float]] = {
            "dt_model": [], "dt_median": [], "dt_persist": [],
            "dy_model": [], "dy_zero": [],
            "kind_model": [], "kind_major": [], "kind_flip": [],
        }
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr, te in cv.split(x, kind.astype(int), groups):
                m_dt = make_regressor(seed).fit(x[tr], dt[tr])
                out["dt_model"].append(float(np.mean(np.abs(m_dt.predict(x[te]) - dt[te]))))
                out["dt_median"].append(float(np.mean(np.abs(np.median(dt[tr]) - dt[te]))))
                out["dt_persist"].append(float(np.mean(np.abs(x[te, INTERVAL_COL] - dt[te]))))

                m_dy = make_regressor(seed).fit(x[tr], dy[tr])
                out["dy_model"].append(float(np.mean(np.abs(m_dy.predict(x[te]) - dy[te]))))
                out["dy_zero"].append(float(np.mean(np.abs(dy[te]))))

                m_k = make_model(seed).fit(x[tr], kind[tr].astype(int))
                out["kind_model"].append(float(np.mean(m_k.predict(x[te]) == kind[te])))
                out["kind_major"].append(float(np.mean(kind[te] == (kind[tr].mean() > 0.5))))
                out["kind_flip"].append(float(np.mean((1.0 - x[te, KIND_COL]) == kind[te])))
        report["per_cut"][str(frac)] = {
            "n_samples": len(items),
            "n_stars": n_stars,
            "metrics": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in out.items()},
        }
        m = report["per_cut"][str(frac)]["metrics"]
        print(
            f"cut {frac:.0%}: n={len(items):3d}/{n_stars:2d} stars | dt {m['dt_model']['mean']:.2f} d "
            f"vs median {m['dt_median']['mean']:.2f} | kind {m['kind_model']['mean']:.3f} "
            f"vs flip {m['kind_flip']['mean']:.3f}"
        )

    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/forecast_tess.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {ROOT / 'results/forecast_tess.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
