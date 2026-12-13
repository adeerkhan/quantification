#!/usr/bin/env python3
"""Lomb-Scargle baseline for rotation-period recovery, at two noise levels.

The literature treats the period as readily measurable and benchmarks learned
estimators against the Lomb-Scargle periodogram (S3, S4), and the reference
surface-mapping work uses 2% photometric noise (S2). So this re-runs the same
simulation at 0.5% and 2% noise and scores the standard periodogram, to check
whether the GNN's lead survives the field's baseline and realistic noise.

Usage:  uv run python scripts/earthlight_period_baselines.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astropy.timeseries import LombScargle

from quantification.earthshine import CLASSES, simulate_planet

N_CURVES = 600
SEEDS = (0, 1, 2)
NOISE = (0.005, 0.02)
PERIOD_RANGE = (0.5, 10.0)
CLOUD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
OUT = ROOT / (f"results/earthlight_period_ls_cloud{CLOUD:g}.json" if CLOUD else "results/earthlight_period_ls.json")


def build(seed: int, noise: float):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(N_CURVES):
        kind = CLASSES[int(rng.integers(len(CLASSES)))]
        period = float(np.exp(rng.uniform(np.log(PERIOD_RANGE[0]), np.log(PERIOD_RANGE[1]))))
        t, flux = simulate_planet(kind, rng, period=period, days=20.0, n_steps=960,
                                  noise=noise, cloud_cover=CLOUD)
        rows.append((t, flux, period))
    return rows


def ls_period(t: np.ndarray, y: np.ndarray) -> float:
    freq = np.linspace(1.0 / PERIOD_RANGE[1], 1.0 / PERIOD_RANGE[0], 4000)
    power = LombScargle(t, y).power(freq, normalization="standard")
    return float(1.0 / freq[int(np.argmax(power))])


def main() -> None:
    t0 = time.perf_counter()
    report: dict = {"n_curves": N_CURVES, "seeds": list(SEEDS),
                    "period_range_days": list(PERIOD_RANGE), "per_noise": {}}
    for noise in NOISE:
        mae_all, rel_all, r2_all = [], [], []
        mae_r, rel_r = [], []
        for seed in SEEDS:
            rows = build(seed, noise)
            truth = np.array([r[2] for r in rows])
            # multi-band consensus: median of the six band periodograms
            preds, preds_r = [], []
            for t, flux, _ in rows:
                preds.append(float(np.median([ls_period(t, flux[:, b]) for b in range(flux.shape[1])])))
                preds_r.append(ls_period(t, flux[:, 2]))
            for pred, store_mae, store_rel in ((np.array(preds), mae_all, rel_all), (np.array(preds_r), mae_r, rel_r)):
                store_mae.append(float(np.mean(np.abs(pred - truth))))
                store_rel.append(float(np.mean(np.abs(pred - truth) / truth)))
            lt = np.log(truth)
            lp = np.log(np.clip(preds, 1e-3, None))
            ss_res = float(np.sum((lt - lp) ** 2))
            ss_tot = float(np.sum((lt - lt.mean()) ** 2))
            r2_all.append(1.0 - ss_res / ss_tot)
            print(f"noise {noise:.3f} seed {seed}: LS multi-band MAE "
                  f"{mae_all[-1]:.2f} d, rel {rel_all[-1]:.2f}, R2 {r2_all[-1]:.3f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        report["per_noise"][str(noise)] = {
            "ls_multiband": {
                "mae_days": {"mean": float(np.mean(mae_all)), "std": float(np.std(mae_all))},
                "rel_err": {"mean": float(np.mean(rel_all)), "std": float(np.std(rel_all))},
                "r2": {"mean": float(np.mean(r2_all)), "std": float(np.std(r2_all))},
            },
            "ls_single_band": {
                "mae_days": {"mean": float(np.mean(mae_r)), "std": float(np.std(mae_r))},
                "rel_err": {"mean": float(np.mean(rel_r)), "std": float(np.std(rel_r))},
            },
        }
    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / f"results/earthlight_period_ls{('_cloud' + format(CLOUD, 'g')) if CLOUD else ''}.json").write_text(json.dumps(report, indent=2))
    for noise in NOISE:
        r = report["per_noise"][str(noise)]["ls_multiband"]
        print(f"noise {noise:.3f}: Lomb-Scargle MAE {r['mae_days']['mean']:.2f} d, "
              f"rel {r['rel_err']['mean']:.2f}, R2 {r['r2']['mean']:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
