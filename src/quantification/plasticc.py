"""Minimal PLAsTiCC ingestion.

The challenge files use one row per detection:

    object_id, mjd, passband, flux, flux_err, detected_bool

Training metadata carries ``true_target``. The smoke experiment keeps one band
per object (the best-sampled detection band); multi-band curves arrive with the
graph network in Stage 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .synth import LightCurve


def load_training(
    lightcurve_path: str, metadata_path: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(metadata_path, compression="infer")
    lc = pd.read_csv(lightcurve_path, compression="infer")
    return lc, meta


def curves_for_targets(
    lc: pd.DataFrame,
    meta: pd.DataFrame,
    targets: list[int],
    n_per_class: int = 400,
    min_points: int = 20,
    band: int | None = None,
    seed: int = 0,
) -> list[LightCurve]:
    """Single-band light curves for the requested true targets."""
    targets = sorted(targets)
    label_of = {t: i for i, t in enumerate(targets)}
    meta = meta[meta["true_target"].isin(targets)].copy()
    meta["label"] = meta["true_target"].map(label_of)

    wanted = set(meta["object_id"].tolist())
    lc = lc[lc["object_id"].isin(wanted)]
    if "detected_bool" in lc.columns:
        lc = lc[lc["detected_bool"] == 1]
    lc = lc.sort_values(["object_id", "passband", "mjd"])

    rng = np.random.default_rng(seed)
    by_label: dict[int, list[LightCurve]] = {label: [] for label in label_of.values()}
    label_of_id = dict(zip(meta["object_id"], meta["label"]))

    for oid, obj in lc.groupby("object_id", sort=False):
        label = int(label_of_id[oid])
        if len(by_label[label]) >= n_per_class:
            continue
        if band is not None:
            obj = obj[obj["passband"] == band]
        else:
            counts = obj.groupby("passband").size()
            if counts.empty:
                continue
            obj = obj[obj["passband"] == int(counts.idxmax())]
        t = obj["mjd"].to_numpy(dtype=float)
        y = obj["flux"].to_numpy(dtype=float)
        keep = np.isfinite(t) & np.isfinite(y)
        t, y = t[keep], y[keep]
        if t.size < min_points or np.ptp(t) <= 0:
            continue
        t = t - t.min()
        by_label[label].append(
            LightCurve(t=t, y=y, label=label, meta={"object_id": int(oid)})
        )

    curves: list[LightCurve] = []
    for label, items in by_label.items():
        if len(items) > n_per_class:
            picks = rng.choice(len(items), size=n_per_class, replace=False)
            items = [items[i] for i in picks]
        curves.extend(items)
    rng.shuffle(curves)
    return curves
