#!/usr/bin/env python3
"""Recover a planet's rotation period from its scattered light (GPU).

The hardest version of the "what does the light contain" question: a periodic
modulation is only visible through the surface pattern, so the model has to
read the time structure, not the mean colour. Simulated labels are unlimited,
so this trains a GNN at full density on CUDA.

Targets: log period. Metrics: MAE in days, relative error, and the naive
baseline of predicting the training median.

Usage:  uv run python scripts/earthlight_period.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from quantification.earthshine import CLASSES, simulate_planet
from quantification.gnn import BAND_FEATURES, HierarchicalGNN, band_graph, collate
from quantification.multiband import MultiCurve, band_feature_matrix

N_CURVES = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
NOISE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.005
CLOUD = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
TAG = f"_{NOISE:g}" if len(sys.argv) > 2 else ""
if CLOUD:
    TAG += f"_cloud{CLOUD:g}"
SEEDS = (0, 1, 2)
EPOCHS = 100
BATCH = 16
PERIOD_RANGE = (0.5, 10.0)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build(seed: int) -> tuple[list[MultiCurve], np.ndarray]:
    rng = np.random.default_rng(seed)
    curves, periods = [], []
    for i in range(N_CURVES):
        kind = CLASSES[int(rng.integers(len(CLASSES)))]
        # log-uniform period so short and long spins are equally represented
        period = float(np.exp(rng.uniform(np.log(PERIOD_RANGE[0]), np.log(PERIOD_RANGE[1]))))
        t, flux = simulate_planet(kind, rng, period=period, days=20.0, n_steps=960,
                                  noise=NOISE, cloud_cover=CLOUD)
        curves.append(
            MultiCurve(i, 0, {b: (t, flux[:, b]) for b in range(flux.shape[1])})
        )
        periods.append(period)
    return curves, np.log(np.asarray(periods))


def _store(curves) -> dict:
    store = {}
    for i, c in enumerate(curves):
        for b, (t, y) in c.bands.items():
            store[(i, b)] = band_graph(t, y)
    return store


def train_gnn(store, y, tr, te, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HierarchicalGNN(
        hidden=64, n_layers=3, n_heads=4, n_classes=1, band_feat_dim=BAND_FEATURES,
        regression=True,
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = torch.from_numpy(y).float().to(DEVICE).unsqueeze(1)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(tr)
        for lo in range(0, order.size, BATCH):
            chunk = [int(v) for v in order[lo : lo + BATCH]]
            batch = collate(chunk, store).to(DEVICE)
            opt.zero_grad()
            pred, _ = model(batch)
            F.mse_loss(pred, yt[chunk]).backward()
            opt.step()
        sched.step()
    model.eval()
    out = []
    with torch.no_grad():
        for lo in range(0, te.size, 64):
            chunk = [int(v) for v in te[lo : lo + 64]]
            pred, _ = model(collate(chunk, store).to(DEVICE))
            out.append(pred.squeeze(1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    print(f"device: {DEVICE}", flush=True)
    t0 = time.perf_counter()
    report: dict = {
        "device": str(DEVICE),
        "n_curves": N_CURVES,
        "noise": NOISE,
        "cloud_cover": CLOUD,
        "period_range_days": list(PERIOD_RANGE),
        "epochs": EPOCHS,
        "seeds": list(SEEDS),
        "gnn": {"mae_days": [], "rel_err": [], "r2": []},
        "features": {"mae_days": [], "rel_err": [], "r2": []},
        "naive": {"mae_days": [], "rel_err": [], "r2": []},
    }
    for seed in SEEDS:
        curves, y = build(seed)
        tr, te = train_test_split(np.arange(len(curves)), test_size=0.3, random_state=seed)
        truth = np.exp(y[te])

        pred_log = train_gnn(_store(curves), y, tr, te, seed)
        pred = np.exp(pred_log)
        report["gnn"]["mae_days"].append(float(np.mean(np.abs(pred - truth))))
        report["gnn"]["rel_err"].append(float(np.mean(np.abs(pred - truth) / truth)))
        ss_res = float(np.sum((y[te] - pred_log) ** 2))
        ss_tot = float(np.sum((y[te] - y[te].mean()) ** 2))
        report["gnn"]["r2"].append(1.0 - ss_res / ss_tot)

        x, _ = band_feature_matrix(curves)
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                            max_leaf_nodes=31, min_samples_leaf=10,
                                            l2_regularization=1.0, random_state=seed)
        reg.fit(x[tr], y[tr])
        pf = np.exp(reg.predict(x[te]))
        report["features"]["mae_days"].append(float(np.mean(np.abs(pf - truth))))
        report["features"]["rel_err"].append(float(np.mean(np.abs(pf - truth) / truth)))
        ss_res = float(np.sum((y[te] - np.log(pf)) ** 2))
        report["features"]["r2"].append(1.0 - ss_res / ss_tot)

        naive = np.full_like(truth, float(np.median(np.exp(y[tr]))))
        report["naive"]["mae_days"].append(float(np.mean(np.abs(naive - truth))))
        report["naive"]["rel_err"].append(float(np.mean(np.abs(naive - truth) / truth)))
        report["naive"]["r2"].append(0.0)

        print(
            f"seed {seed}: GNN MAE {report['gnn']['mae_days'][-1]:.2f} d, "
            f"rel {report['gnn']['rel_err'][-1]:.2f} | features MAE "
            f"{report['features']['mae_days'][-1]:.2f} d, rel {report['features']['rel_err'][-1]:.2f} "
            f"({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )

    for key in ("gnn", "features", "naive"):
        for metric in ("mae_days", "rel_err", "r2"):
            vals = report[key][metric]
            report[key][metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "per_seed": vals,
            }
    (ROOT / f"results/earthlight_period{TAG}.json").write_text(json.dumps(report, indent=2))
    for key in ("gnn", "features", "naive"):
        r = report[key]
        print(
            f"{key:9s}: MAE {r['mae_days']['mean']:.2f} d | rel {r['rel_err']['mean']:.2f} | "
            f"R2 {r['r2']['mean']:.3f}"
        )
    print(f"wrote {ROOT / f'results/earthlight_period{TAG}.json'}")


if __name__ == "__main__":
    main()
