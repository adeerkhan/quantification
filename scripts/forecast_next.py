#!/usr/bin/env python3
"""Forecast the next turning point from the prefix of a light curve.

For every band of every object: cut the 150-day window at a given time, describe
the prefix (event features + the last event's time, amplitude, prominence and
spacing), and predict the next turning point of the full curve after the last
observed sample:

* ``dt``   - days to the next event,
* ``dy``   - amplitude change (full-curve normalized flux),
* ``kind`` - peak or trough.

Baselines are the honest trivial ones: the training-median interval, repeating
the last interval, no amplitude change, and repeating / flipping the last kind.
Two cuts are evaluated: at the brightest point (0 d) and 25 days before it, so
the conclusions are not an artifact of one truncation.

Usage:  uv run python scripts/forecast_next.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import train_test_split

from quantification.features import FEATURE_NAMES, summarize
from quantification.models import make_model, make_regressor
from quantification.multiband import curves_multiband
from quantification.plasticc import load_training
from quantification.quantify import quantify

TARGETS = [90, 42, 16, 92, 88]
SEEDS = (0, 1, 2)
CUTS = (0.0, -25.0)
KIND_COL = len(FEATURE_NAMES) + 3
INTERVAL_COL = len(FEATURE_NAMES) + 5


def samples_for_curve(
    t: np.ndarray, y: np.ndarray, cut: float
) -> tuple[list[float], float, float, float] | None:
    """Prefix description + the next turning point after the last observed sample."""
    qc = quantify(t, y)
    kinds = np.asarray(qc.kind)
    sig = np.isin(kinds, ("peak", "trough"))
    et, ey, ek, ep = qc.t[sig], qc.y[sig], kinds[sig], qc.prominence[sig]

    pre = qc.sample_t <= cut
    if pre.sum() < 3:
        return None
    t_ref = float(qc.sample_t[pre][-1])
    y_ref = float(qc.sample_y[pre][-1])

    after = et > t_ref
    if not after.any():
        return None
    nxt = int(np.nonzero(after)[0][0])
    dt = float(et[nxt] - t_ref)
    dy = float(ey[nxt] - y_ref)
    kind = 1.0 if ek[nxt] == "peak" else 0.0

    qp = quantify(t[t <= cut], y[t <= cut])
    before = et <= t_ref
    if before.any():
        last = int(np.nonzero(before)[0][-1])
        intervals = np.diff(et[: last + 1])
        extra = [
            t_ref - float(et[last]),
            float(ey[last]),
            float(ep[last]),
            1.0 if ek[last] == "peak" else 0.0,
            float(np.median(intervals)) if intervals.size else 0.0,
            float(intervals[-1]) if intervals.size else 0.0,
            1.0,
        ]
    else:  # no turning point yet: sentinel values keep the layout fixed
        extra = [t_ref - float(et[0]) if et.size else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return list(summarize(qp).values()) + extra, dt, dy, kind


def run_cut(curves, cut: float) -> dict:
    rows, obj, tgt = [], [], []
    for i, c in enumerate(curves):
        for t, y in c.bands.values():
            s = samples_for_curve(t, y, cut)
            if s is None:
                continue
            rows.append(s[0])
            tgt.append(s[1:])
            obj.append(i)
    x = np.asarray(rows, dtype=float)
    obj = np.asarray(obj)
    dt, dy, kind = (np.asarray(v, dtype=float) for v in zip(*tgt))
    print(f"cut {cut:+.0f} d: {x.shape[0]} band samples from {len(set(obj.tolist()))} objects")

    out: dict[str, list[float]] = {
        "dt_model": [], "dt_median": [], "dt_persist": [],
        "dy_model": [], "dy_zero": [],
        "kind_model": [], "kind_major": [], "kind_flip": [],
    }
    for seed in SEEDS:
        ids = np.unique(obj)
        tr_ids, te_ids = train_test_split(ids, test_size=0.3, random_state=seed)
        tr = np.isin(obj, tr_ids)
        te = np.isin(obj, te_ids)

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

    return {
        "n_samples": int(x.shape[0]),
        "n_objects": int(len(set(obj.tolist()))),
        "metrics": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in out.items()},
    }


def main() -> None:
    t0 = time.perf_counter()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    curves = curves_multiband(
        lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
        window=150.0, seed=0,
    )
    report = {"cuts": list(CUTS), "seeds": list(SEEDS), "n_features": len(FEATURE_NAMES) + 7, "per_cut": {}}
    for cut in CUTS:
        r = run_cut(curves, cut)
        report["per_cut"][str(cut)] = r
        m = r["metrics"]
        print(
            f"  dt MAE model {m['dt_model']['mean']:.2f} d | median {m['dt_median']['mean']:.2f} "
            f"| persistence {m['dt_persist']['mean']:.2f}"
        )
        print(f"  dy MAE model {m['dy_model']['mean']:.3f} | zero {m['dy_zero']['mean']:.3f}")
        print(
            f"  kind acc model {m['kind_model']['mean']:.3f} | majority {m['kind_major']['mean']:.3f} "
            f"| flip {m['kind_flip']['mean']:.3f}"
        )
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/forecast_next.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {ROOT / 'results/forecast_next.json'}")


if __name__ == "__main__":
    main()
