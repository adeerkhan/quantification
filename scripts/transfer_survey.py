#!/usr/bin/env python3
"""Cross-survey transfer: train on TESS light, test on Kepler light.

Both surveys are single-channel here, labeled by the same GCVS classes through
HEASARC. The question is whether the event representation learned on one survey
transfers to another instrument, cadence and bandpass - the real-data version of
H2 - and whether adding the second survey helps when both are available.

Usage:  uv run python scripts/transfer_survey.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from quantification.features import summarize
from quantification.models import macro_f1
from quantification.quantify import quantify

N_MAX = 2000
CLASSES = ["Cepheid", "RR Lyrae", "Eclipsing", "Mira", "Delta Sct"]
MANIFESTS = {
    "TESS": ROOT / "data/raw/tess/manifest.csv",
    "Kepler": ROOT / "data/raw/kepler/manifest.csv",
}


def gcv_class(gcvs_type: str) -> str | None:
    base = re.split(r"[/+:]", gcvs_type.upper())[0].strip()
    if base.startswith("DCEP") or base == "CEP":
        return "Cepheid"
    if base.startswith("RR"):
        return "RR Lyrae"
    if base in ("EA", "EB", "EW"):
        return "Eclipsing"
    if base == "M":
        return "Mira"
    if base.startswith("DSCT"):
        return "Delta Sct"
    return None


def _load(rel_path: str) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        data = np.loadtxt(ROOT / rel_path, delimiter=",", skiprows=1)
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


def load_survey(name: str) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    out = []
    with MANIFESTS[name].open() as fh:
        for r in csv.DictReader(fh):
            cls = r.get("class") or gcv_class(r.get("gcvs_type", ""))
            if cls not in CLASSES:
                continue
            loaded = _load(r["file"])
            if loaded is None:
                continue
            t, y = loaded
            out.append((r["name"], cls, t, y))
    return out


def features(curves) -> np.ndarray:
    rows = []
    for _, _, t, y in curves:
        qc = quantify(t, y)
        rows.append(list(summarize(qc).values()) + [float(t.size), 1.0])
    return np.asarray(rows, dtype=float)


def grouped_cv(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> float:
    n_splits = max(2, min(4, len(set(groups.tolist())), int(np.bincount(y).min())))
    scores = []
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(x, y, groups):
        model = RandomForestClassifier(n_estimators=400, random_state=seed).fit(x[tr], y[tr])
        scores.append(macro_f1(y[te], model.predict(x[te])))
    return float(np.mean(scores))


def _present(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labs = np.unique(y)
    remap = {int(v): i for i, v in enumerate(labs)}
    return np.array([remap[int(v)] for v in y]), labs


def main() -> None:
    t0 = time.perf_counter()
    data = {name: load_survey(name) for name in MANIFESTS}
    for name, curves in data.items():
        counts = {c: sum(1 for row in curves if row[1] == c) for c in CLASSES}
        print(f"{name}: {len(curves)} curves, " + ", ".join(f"{c} {n}" for c, n in counts.items()))

    label_of = {c: i for i, c in enumerate(CLASSES)}
    report: dict = {"classes": CLASSES, "counts": {}}
    feats = {name: features(curves) for name, curves in data.items()}
    ys = {name: np.array([label_of[c[1]] for c in curves]) for name, curves in data.items()}
    groups = {name: np.array([c[0] for c in curves]) for name, curves in data.items()}
    for name in data:
        report["counts"][name] = int(len(ys[name]))

    tess_tr = np.ones(len(ys["TESS"]), dtype=bool)  # all TESS curves for the transfer

    # 1. in-survey references
    report["tess_cv"] = grouped_cv(feats["TESS"], ys["TESS"], groups["TESS"])
    yk, labs_k = _present(ys["Kepler"])
    report["kepler_cv"] = grouped_cv(feats["Kepler"], yk, groups["Kepler"])
    report["kepler_cv_classes"] = [CLASSES[i] for i in labs_k]

    # 2. zero-shot TESS -> Kepler
    model = RandomForestClassifier(n_estimators=400, random_state=0).fit(
        feats["TESS"][tess_tr], ys["TESS"][tess_tr]
    )
    pred = model.predict(feats["Kepler"])
    present = np.unique(ys["Kepler"])
    report["tess_to_kepler"] = {
        "macro_f1_present_classes": macro_f1(ys["Kepler"], pred),
        "classes_present": [CLASSES[i] for i in present],
        "chance": float(1.0 / len(present)),
        "accuracy": float(np.mean(pred == ys["Kepler"])),
    }

    # 3. both surveys -> Kepler folds (labels restricted to Kepler's classes)
    shared = np.isin(ys["TESS"], labs_k)
    ys_tess_shared = np.array([int(np.where(labs_k == v)[0][0]) for v in ys["TESS"][shared]])
    n_splits = max(2, min(4, len(set(groups["Kepler"].tolist())), int(np.bincount(yk).min())))
    scores = []
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, te in cv.split(feats["Kepler"], yk, groups["Kepler"]):
        x = np.vstack([feats["TESS"][shared], feats["Kepler"][tr]])
        yy = np.concatenate([ys_tess_shared, yk[tr]])
        m = RandomForestClassifier(n_estimators=400, random_state=0).fit(x, yy)
        scores.append(macro_f1(yk[te], m.predict(feats["Kepler"][te])))
    report["both_to_kepler_cv"] = float(np.mean(scores))

    # 4. per-survey standardization: unsupervised domain adaptation, no labels
    zf = {name: (v - v.mean(0)) / (v.std(0) + 1e-9) for name, v in feats.items()}
    norm: dict = {
        "tess_cv": grouped_cv(zf["TESS"], ys["TESS"], groups["TESS"]),
        "kepler_cv": grouped_cv(zf["Kepler"], yk, groups["Kepler"]),
    }
    model_z = RandomForestClassifier(n_estimators=400, random_state=0).fit(
        zf["TESS"], ys["TESS"]
    )
    pred_z = model_z.predict(zf["Kepler"])
    norm["tess_to_kepler"] = {
        "macro_f1_present_classes": macro_f1(ys["Kepler"], pred_z),
        "accuracy": float(np.mean(pred_z == ys["Kepler"])),
    }
    scores_z = []
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, te in cv.split(zf["Kepler"], yk, groups["Kepler"]):
        x = np.vstack([zf["TESS"][shared], zf["Kepler"][tr]])
        yy = np.concatenate([ys_tess_shared, yk[tr]])
        m = RandomForestClassifier(n_estimators=400, random_state=0).fit(x, yy)
        scores_z.append(macro_f1(yk[te], m.predict(zf["Kepler"][te])))
    norm["both_to_kepler_cv"] = float(np.mean(scores_z))
    report["normalized"] = norm

    report["runtime_s"] = time.perf_counter() - t0
    (ROOT / "results/transfer_survey.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "runtime_s"}, indent=2))
    print(f"wrote {ROOT / 'results/transfer_survey.json'} ({report['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
