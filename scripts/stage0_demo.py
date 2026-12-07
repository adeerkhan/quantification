#!/usr/bin/env python3
"""Stage 0: end-to-end synthetic demo of light-curve quantification.

Builds a near cohort (train + in-distribution test) and a far cohort
(shifted test: dilated, dimmed, noisier, sparser). Quantifies every curve
into a turning-point visibility graph, trains two classifiers, and runs a
first deletion audit.

Usage:  uv run python scripts/stage0_demo.py [seed]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from quantification.audit import delete_windows, prominent_indices
from quantification.features import FEATURE_NAMES, bin_features, summarize
from quantification.models import make_model, macro_f1, per_class_f1
from quantification.quantify import quantify
from quantification.synth import CLASSES, generate_cohort


def feature_matrix(curves, qcs, kind: str) -> np.ndarray:
    if kind == "events":
        return np.array([list(summarize(q).values()) for q in qcs], dtype=float)
    return np.stack([bin_features(q) for q in qcs])


def run_audit(model, curves, qcs, test_idx, rng):
    drops_t, drops_r = [], []
    for i in test_idx:
        if curves[i].label != 1:  # eclipsing only
            continue
        qc = qcs[i]
        target = prominent_indices(qc, "trough", fraction=0.5)
        signal = np.where(np.isin(np.asarray(qc.kind), ("peak", "trough")))[0]
        pool = np.setdiff1d(signal, target)
        k = min(target.size, pool.size)
        if target.size == 0 or k == 0:
            continue
        other = rng.choice(pool, size=k, replace=False)
        span = qc.sample_t[-1] - qc.sample_t[0]
        q_target = delete_windows(qc, target, 0.03 * span)
        q_random = delete_windows(qc, other, 0.03 * span)
        if q_target is None or q_random is None:
            continue
        base = model.predict_proba(np.array([list(summarize(qc).values())]))[0, 1]
        p_target = model.predict_proba(np.array([list(summarize(q_target).values())]))[0, 1]
        p_random = model.predict_proba(np.array([list(summarize(q_random).values())]))[0, 1]
        drops_t.append(float(base - p_target))
        drops_r.append(float(base - p_random))
    return drops_t, drops_r


def make_figure(curves, qcs, results, audit, path: Path) -> None:
    fig = plt.figure(figsize=(13.2, 7.8))
    gs = fig.add_gridspec(
        2,
        4,
        height_ratios=[1.0, 1.2],
        left=0.06,
        right=0.98,
        top=0.90,
        bottom=0.09,
        hspace=0.42,
        wspace=0.38,
    )

    for k in range(len(CLASSES)):
        ax = fig.add_subplot(gs[0, k])
        idx = next(i for i, c in enumerate(curves) if c.label == k)
        q = qcs[idx]
        ax.plot(q.sample_t, q.sample_y, color="0.72", lw=0.8)
        kinds = np.asarray(q.kind)
        for name, marker, color in (("peak", "^", "#d1495b"), ("trough", "v", "#00798c")):
            m = kinds == name
            ax.plot(q.t[m], q.y[m], marker, ms=4, color=color, ls="none")
        sup = kinds == "support"
        ax.plot(q.t[sup], q.y[sup], ".", ms=2, color="0.55", ls="none")
        ax.set_title(CLASSES[k], fontsize=10)
        ax.set_xlabel("time [d]", fontsize=8)
        ax.tick_params(labelsize=8)
        if k == 0:
            ax.set_ylabel("normalized flux", fontsize=8)

    ax = fig.add_subplot(gs[1, 0])
    idx = next(i for i, c in enumerate(curves) if c.label == 1 and qcs[i].n_nodes < 120)
    q = qcs[idx]
    ax.plot(q.sample_t, q.sample_y, color="0.78", lw=0.6, zorder=1)
    for i, j in q.edges:
        ax.plot([q.t[i], q.t[j]], [q.y[i], q.y[j]], color="#4c72b0", lw=0.5, alpha=0.18, zorder=2)
    kinds = np.asarray(q.kind)
    ax.plot(q.t[kinds == "peak"], q.y[kinds == "peak"], "^", ms=3, color="#d1495b", zorder=3)
    ax.plot(q.t[kinds == "trough"], q.y[kinds == "trough"], "v", ms=3, color="#00798c", zorder=3)
    ax.set_title(f"visibility graph (n={q.n_nodes}, m={q.n_edges})", fontsize=9)
    ax.set_xlabel("time [d]", fontsize=8)
    ax.tick_params(labelsize=8)

    ax = fig.add_subplot(gs[1, 1])
    x = np.arange(2)
    w = 0.36
    ev = [results["events"]["id_macro_f1"], results["events"]["far_macro_f1"]]
    bn = [results["bins"]["id_macro_f1"], results["bins"]["far_macro_f1"]]
    ax.bar(x - w / 2, ev, w, label="event features", color="#00798c")
    ax.bar(x + w / 2, bn, w, label="binned curve", color="#edae49")
    for xi, v in zip(x - w / 2, ev):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, bn):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["near test", "far test"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("macro F1", fontsize=8)
    ax.set_title("transfer", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(labelsize=8)

    ax = fig.add_subplot(gs[1, 2:])
    vals = [audit["targeted_drop"], audit["random_drop"]]
    bars = ax.bar(["delete main dip", "delete random event"], vals, color=["#d1495b", "#8d99ae"], width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:+.3f}", ha="center", fontsize=9)
    ax.set_ylabel("drop in p(eclipsing)", fontsize=8)
    ax.set_title(
        f"deletion audit: win rate {audit['win_rate']:.0%} over {audit['n_curves']} curves", fontsize=9
    )
    ax.tick_params(labelsize=8)

    fig.suptitle("Stage 0 - synthetic light-curve quantification", fontsize=12)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = np.random.default_rng(seed + 7)

    near = generate_cohort(150, "near", seed=seed)
    far = generate_cohort(100, "far", seed=seed + 1000)
    y_near = np.array([c.label for c in near])
    y_far = np.array([c.label for c in far])

    t0 = time.perf_counter()
    q_near = [quantify(c.t, c.y) for c in near]
    q_far = [quantify(c.t, c.y) for c in far]
    ms_per_curve = 1000.0 * (time.perf_counter() - t0) / (len(near) + len(far))

    tr, te = train_test_split(
        np.arange(len(near)), test_size=0.3, stratify=y_near, random_state=seed
    )

    results: dict[str, dict] = {}
    for kind in ("events", "bins"):
        xn = feature_matrix(near, q_near, kind)
        xf = feature_matrix(far, q_far, kind)
        clf = make_model(seed).fit(xn[tr], y_near[tr])
        pred_id = clf.predict(xn[te])
        pred_far = clf.predict(xf)
        results[kind] = {
            "id_macro_f1": macro_f1(y_near[te], pred_id),
            "far_macro_f1": macro_f1(y_far, pred_far),
            "id_per_class_f1": per_class_f1(y_near[te], pred_id, list(range(len(CLASSES)))),
            "far_per_class_f1": per_class_f1(y_far, pred_far, list(range(len(CLASSES)))),
        }

    event_clf = make_model(seed).fit(
        feature_matrix(near, q_near, "events")[tr], y_near[tr]
    )
    drops_t, drops_r = run_audit(event_clf, near, q_near, te, rng)
    wins = np.mean(np.asarray(drops_t) > np.asarray(drops_r)) if drops_t else 0.0
    audit = {
        "n_curves": len(drops_t),
        "targeted_drop": float(np.mean(drops_t)) if drops_t else 0.0,
        "random_drop": float(np.mean(drops_r)) if drops_r else 0.0,
        "win_rate": float(wins),
    }

    report = {
        "seed": seed,
        "counts": {"n_train": int(tr.size), "n_id_test": int(te.size), "n_far_test": len(far)},
        "timing": {"quantify_ms_per_curve": ms_per_curve},
        "compression": {
            "nodes_per_sample": float(np.mean([q.n_nodes / q.sample_t.size for q in q_near])),
            "signal_events_per_sample": float(
                np.mean([q.signal_mask.sum() / q.sample_t.size for q in q_near])
            ),
            "edges_per_node": float(np.mean([q.n_edges / q.n_nodes for q in q_near])),
        },
        "models": results,
        "audit": audit,
        "feature_names": FEATURE_NAMES,
    }

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "stage0_metrics.json").write_text(json.dumps(report, indent=2))
    make_figure(near, q_near, results, audit, out_dir / "stage0_summary.png")

    def line(name: str, r: dict) -> str:
        return (
            f"  {name:<14} near {r['id_macro_f1']:.3f} | far {r['far_macro_f1']:.3f}"
            f"  (per class far: {' '.join(f'{v:.2f}' for v in r['far_per_class_f1'])})"
        )

    print("Stage 0 - synthetic light-curve quantification")
    print(f"  train {tr.size} | near test {te.size} | far test {len(far)}")
    print(line("event feats", results["events"]))
    print(line("binned curve", results["bins"]))
    print(
        f"  compression   nodes/sample {report['compression']['nodes_per_sample']:.2f}"
        f" | events/sample {report['compression']['signal_events_per_sample']:.2f}"
        f" | edges/node {report['compression']['edges_per_node']:.2f}"
    )
    print(f"  quantify      {ms_per_curve:.1f} ms/curve")
    print(
        f"  audit         targeted {audit['targeted_drop']:+.3f} vs random {audit['random_drop']:+.3f}"
        f" | win rate {audit['win_rate']:.0%} (n={audit['n_curves']})"
    )
    print(f"  wrote {out_dir / 'stage0_metrics.json'} and {out_dir / 'stage0_summary.png'}")


if __name__ == "__main__":
    main()
