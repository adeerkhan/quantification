#!/usr/bin/env python3
"""LYNX-style figures for the multi-band light-curve experiments.

Produces:
  results/fig_bands.png        six-passband grid with turning points
  results/fig_pipeline.png     light curve -> turning points -> graph -> model
  results/fig_performance.png  per-band skill and confusion matrix
  results/fig_attribution.png  exact band Shapley, heatmap and examples
  results/fig_budget.png       matched-budget sparsity head-to-head
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from quantification.multiband import (
    BAND_NAMES,
    BANDS,
    COLOR_OFFSET,
    COLOR_PAIRS,
    COUNT_OFFSET,
    MultiCurve,
    band_feature_matrix,
    curves_multiband,
)
from quantification.plasticc import load_training
from quantification.quantify import quantify

BAND_COLORS = {
    0: "#7b6fd0",
    1: "#3fa45b",
    2: "#d1495b",
    3: "#e08a2e",
    4: "#9b2226",
    5: "#6b4c3b",
}
PEAK = "#d1495b"
TROUGH = "#00798c"
INK = "#222222"
MUTED = "#8a8a8a"
BLUE = "#4c72b0"

TARGETS = [90, 42, 16, 92, 88]
NAMES = {90: "SN Ia", 42: "AGN", 16: "RR Lyr", 92: "SN II", 88: "Microlensing"}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.7,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


CURATED = {90: 178664, 88: 206141, 42: 121440}


def example_curve(
    lc, meta, target: int, min_points: int = 6, object_id: int | None = None
) -> MultiCurve:
    ids = meta.loc[meta["true_target"] == target, "object_id"]
    sub = lc[(lc["detected_bool"] == 1) & (lc["object_id"].isin(set(ids)))]
    if object_id is not None:
        g = sub[sub["object_id"] == object_id]
    else:
        cnt = (
            sub.groupby(["object_id", "passband"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=list(BANDS), fill_value=0)
        )
        ok = (cnt >= min_points).all(axis=1)
        oid = int(cnt.sum(axis=1)[ok].idxmax())
        g = sub[sub["object_id"] == oid]
    oid = int(g["object_id"].iloc[0])
    t0 = float(g["mjd"].min())
    bands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for b in BANDS:
        gb = g[g["passband"] == b]
        bands[b] = (
            gb["mjd"].to_numpy(dtype=float) - t0,
            gb["flux"].to_numpy(dtype=float),
        )
    return MultiCurve(oid, TARGETS.index(target), bands)


def _norm(qc):
    return qc.sample_y


# --------------------------------------------------------------------------- #
# Figure 1: six-passband grid
# --------------------------------------------------------------------------- #
def fig_bands(examples: dict[int, MultiCurve], path: Path) -> None:
    rows = [90, 88, 42]
    fig, axes = plt.subplots(
        len(rows), len(BANDS), figsize=(15.0, 7.0), sharex="row", sharey=False
    )
    for r, target in enumerate(rows):
        mc = examples[target]
        for c, b in enumerate(BANDS):
            ax = axes[r, c]
            if b not in mc.bands:
                ax.axis("off")
                continue
            t, y = mc.bands[b]
            qc = quantify(t, y)
            kinds = np.asarray(qc.kind)
            ax.plot(qc.sample_t, qc.sample_y, color="0.8", lw=0.7, zorder=1)
            ax.plot(qc.sample_t, qc.sample_y, ".", ms=2.0, color="#444444", zorder=2)
            ax.plot(qc.t[kinds == "peak"], qc.y[kinds == "peak"], "^", ms=3.4, color=PEAK, ls="none", zorder=3)
            ax.plot(qc.t[kinds == "trough"], qc.y[kinds == "trough"], "v", ms=3.4, color=TROUGH, ls="none", zorder=3)
            lo, hi = np.percentile(qc.sample_y, [2, 98])
            pad = 0.15 * (hi - lo + 1e-9)
            ax.set_ylim(lo - pad, hi + pad)
            if r == 0:
                ax.set_title(BAND_NAMES[b], fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{NAMES[target]}\nnormalized flux", fontsize=9)
            if r == len(rows) - 1:
                ax.set_xlabel("days since first detection", fontsize=8)
            ax.tick_params(labelsize=7)
    handles = [
        Line2D([], [], marker="o", color="#444", lw=0, ms=3, label="detection"),
        Line2D([], [], marker="^", color=PEAK, lw=0, ms=5, label="turning point: peak"),
        Line2D([], [], marker="v", color=TROUGH, lw=0, ms=5, label="turning point: trough"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), fontsize=9)
    fig.suptitle("Light curves by passband — six channels, as ECG leads", fontsize=13)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.11, hspace=0.28, wspace=0.12)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2: pipeline (data -> nodes -> graph -> model)
# --------------------------------------------------------------------------- #
def _box(ax, x, y, w, h, text, fc="#eef3fb", ec=BLUE, fs=9.5):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            transform=ax.transAxes,
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.9,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fs,
        color=INK,
    )


def _arrow(ax, x0, y0, x1, y1, color="#666666"):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=0.9,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def fig_pipeline(mc: MultiCurve, name: str, path: Path) -> None:
    fig = plt.figure(figsize=(15.0, 8.4))
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 1.0],
        left=0.05,
        right=0.985,
        top=0.91,
        bottom=0.04,
        hspace=0.34,
        wspace=0.26,
    )

    # a1: all bands overlaid
    ax = fig.add_subplot(gs[0, 0])
    for b in BANDS:
        if b not in mc.bands:
            continue
        t, y = mc.bands[b]
        ax.plot(t, quantify(t, y).sample_y, color=BAND_COLORS[b], lw=0.9, alpha=0.85, label=BAND_NAMES[b])
    ax.set_title("6-band light curve", fontsize=11)
    ax.set_xlabel("days since first detection")
    ax.set_ylabel("normalized flux")
    ax.legend(ncol=3, fontsize=7.5, loc="upper right", handlelength=1.2, columnspacing=0.8)

    # a2: turning points on the r band
    band = 2 if 2 in mc.bands else next(iter(mc.bands))
    t, y = mc.bands[band]
    qc = quantify(t, y)
    kinds = np.asarray(qc.kind)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(qc.sample_t, qc.sample_y, color="0.82", lw=0.8)
    ax.plot(qc.sample_t, qc.sample_y, ".", ms=2.2, color="#555555")
    sig = np.isin(kinds, ("peak", "trough"))
    sup = kinds == "support"
    ax.plot(qc.t[sup], qc.y[sup], "o", ms=2.6, mfc="white", mec=MUTED, mew=0.7, ls="none")
    ax.plot(qc.t[kinds == "peak"], qc.y[kinds == "peak"], "^", ms=5, color=PEAK, ls="none")
    ax.plot(qc.t[kinds == "trough"], qc.y[kinds == "trough"], "v", ms=5, color=TROUGH, ls="none")
    ax.set_title(f"Turning points ({BAND_NAMES[band]} band)", fontsize=11)
    ax.set_xlabel("days since first detection")
    ax.set_ylabel("normalized flux")
    ax.text(
        0.03,
        0.95,
        f"{qc.sample_t.size} detections  →  {qc.n_nodes} nodes\n"
        f"({sig.sum()} extrema + {sup.sum()} supports + 2 ends)",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
        va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
    )

    # a3: visibility graph on the r band
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(qc.sample_t, qc.sample_y, color="0.9", lw=0.7, zorder=1)
    for i, j in qc.edges:
        ax.plot([qc.t[i], qc.t[j]], [qc.y[i], qc.y[j]], color=BLUE, lw=0.6, alpha=0.35, zorder=2)
    ax.plot(qc.t[kinds == "peak"], qc.y[kinds == "peak"], "^", ms=5, color=PEAK, zorder=3)
    ax.plot(qc.t[kinds == "trough"], qc.y[kinds == "trough"], "v", ms=5, color=TROUGH, zorder=3)
    ax.plot(qc.t[sig], qc.y[sig], "o", ms=3.2, color=BLUE, zorder=4)
    ax.set_title(f"Visibility graph (n={qc.n_nodes}, m={qc.n_edges})", fontsize=11)
    ax.set_xlabel("days since first detection")
    ax.set_ylabel("normalized flux")

    # b: schematic
    ax = fig.add_subplot(gs[1, :])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.005, 0.95, "b", transform=ax.transAxes, fontsize=14, style="italic", va="top")
    ax.text(0.03, 0.95, "Per-band graphs  →  26 event features  →  multi-band classifier", transform=ax.transAxes, fontsize=10, va="top", color="#333333")

    # six mini panels with real band curves
    lefts = [0.012, 0.115]
    bottoms = [0.56, 0.32, 0.08]
    for k, b in enumerate(BANDS):
        x = lefts[k % 2]
        y = bottoms[k // 2]
        if b not in mc.bands:
            continue
        ins = ax.inset_axes([x, y, 0.088, 0.20])
        t, yb = mc.bands[b]
        q = quantify(t, yb)
        qk = np.asarray(q.kind)
        ins.plot(q.sample_t, q.sample_y, color="0.82", lw=0.6)
        ins.plot(q.t[qk == "peak"], q.y[qk == "peak"], "^", ms=2.0, color=PEAK, ls="none")
        ins.plot(q.t[qk == "trough"], q.y[qk == "trough"], "v", ms=2.0, color=TROUGH, ls="none")
        ins.set_xticks([])
        ins.set_yticks([])
        for s in ins.spines.values():
            s.set_visible(False)
        ax.text(x + 0.044, y + 0.205, BAND_NAMES[b], transform=ax.transAxes, ha="center", fontsize=9)

    ax.text(0.055, 0.86, "per-band event graphs", transform=ax.transAxes, ha="center", fontsize=9, color="#333333")

    _arrow(ax, 0.212, 0.42, 0.255, 0.42)
    _box(ax, 0.255, 0.30, 0.13, 0.25, "26 event\nfeatures\nper band", fc="#eef3fb")
    _arrow(ax, 0.388, 0.42, 0.425, 0.42)
    _box(ax, 0.425, 0.30, 0.135, 0.25, "concatenate\n6 bands\n(+ mask)", fc="#f5f0e8", ec="#b08968")
    _arrow(ax, 0.563, 0.42, 0.600, 0.42)
    _box(ax, 0.600, 0.30, 0.095, 0.25, "GBDT\nclassifier", fc="#e9f2ea", ec="#3fa45b")
    _arrow(ax, 0.698, 0.42, 0.735, 0.42)

    # output class boxes
    out_names = ["SN Ia", "AGN", "RR Lyr", "SN II", "Microlensing"]
    for k, out_name in enumerate(out_names):
        y = 0.73 - k * 0.135
        ax.add_patch(
            FancyBboxPatch(
                (0.745, y),
                0.135,
                0.10,
                boxstyle="round,pad=0.006,rounding_size=0.010",
                transform=ax.transAxes,
                facecolor="#f7f7f7",
                edgecolor="#999999",
                linewidth=0.7,
            )
        )
        ax.text(0.8125, y + 0.05, out_name, transform=ax.transAxes, ha="center", va="center", fontsize=8.5)
    ax.text(0.845, 0.06, "class scores", transform=ax.transAxes, ha="center", fontsize=8, color="#666666")

    fig.suptitle(
        f"Light-curve quantification pipeline — PLAsTiCC object {mc.object_id} ({name})",
        fontsize=13,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 3: per-band skill and confusion
# --------------------------------------------------------------------------- #
def fig_performance(path: Path) -> None:
    report = json.loads((ROOT / "results/stage2_multiband.json").read_text())
    arrays = np.load(ROOT / "results/stage2_arrays.npz")
    y_true = arrays["y_test"]
    y_pred = arrays["pred_test"]
    class_names = report["shapley"]["classes"]

    fig = plt.figure(figsize=(14.0, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.30, left=0.07, right=0.98, top=0.84, bottom=0.16)

    ax = fig.add_subplot(gs[0, 0])
    bands = list(report["single_band"].keys())
    values = [report["single_band"][b]["macro_f1"] for b in bands]
    ns = [report["single_band"][b]["n_test"] for b in bands]
    all_f1 = report["models"]["all_bands_dropout"]["macro_f1"]
    xs = np.arange(len(bands) + 1)
    colors = [BAND_COLORS[[v for v in BANDS if BAND_NAMES[v] == b][0]] for b in bands] + ["#222222"]
    ax.bar(xs, values + [all_f1], color=colors, width=0.68)
    for i, (v, n) in enumerate(zip(values, ns)):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        ax.text(i, 0.03, f"n={n}", ha="center", fontsize=7, color="white" if v > 0.2 else "#333")
    ax.text(len(bands), all_f1 + 0.02, f"{all_f1:.2f}", ha="center", fontsize=9, weight="bold")
    ax.axhline(0.2, color="#999999", ls="--", lw=0.8)
    ax.set_ylabel("macro F1  (chance = 0.20)")
    ax.set_xticks(xs, bands + ["all\nbands"])
    ax.set_xlim(-0.6, len(bands) + 0.6)
    ax.set_ylim(0, 1.0)
    ax.set_title("Single-band vs multi-band skill", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    n = len(class_names)
    cm = np.zeros((n, n), dtype=float)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if cm_norm[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(n), class_names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(n), class_names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized)", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("Multi-band results on 900 real PLAsTiCC light curves", fontsize=12)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 4: band Shapley attribution
# --------------------------------------------------------------------------- #
def fig_attribution(path: Path) -> None:
    report = json.loads((ROOT / "results/stage2_multiband.json").read_text())
    arrays = np.load(ROOT / "results/stage2_arrays.npz")
    phi = arrays["phi"]
    y_true = arrays["y_test"]
    y_pred = arrays["pred_test"]
    class_names = report["shapley"]["classes"]
    bands = report["shapley"]["bands"]
    signed = np.array([report["shapley"]["mean_signed"][c] for c in class_names])
    vmax = float(np.abs(signed).max())

    fig = plt.figure(figsize=(14.5, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45], wspace=0.32, left=0.09, right=0.98, top=0.86, bottom=0.13)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(signed, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(signed.shape[0]):
        for j in range(signed.shape[1]):
            ax.text(j, i, f"{signed[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(signed[i, j]) > 0.6 * vmax else "#222222")
    ax.set_xticks(range(len(bands)), bands)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=8.5)
    ax.set_xlabel("band")
    ax.set_title("Mean band Shapley for the true class", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("φ (probability)", fontsize=8)

    show = ["SN Ia", "RR Lyr", "AGN"]
    sub = gs[0, 1].subgridspec(3, 1, hspace=0.30)
    xs = np.arange(len(bands))
    for k, name in enumerate(show):
        axk = fig.add_subplot(sub[k])
        c = class_names.index(name)
        correct = np.where((y_true == c) & (y_pred == c))[0]
        pick = correct[np.argmax(np.abs(phi[correct]).sum(axis=1))] if correct.size else None
        if pick is not None:
            vals = phi[pick]
            axk.bar(xs, vals, 0.62, color=["#2a6fdb" if v >= 0 else "#d1495b" for v in vals])
        axk.axhline(0, color="#555555", lw=0.8)
        axk.set_xlim(-0.6, len(bands) - 0.4)
        axk.set_xticks(xs, bands if k == len(show) - 1 else [])
        if k < len(show) - 1:
            axk.set_xticklabels([])
        axk.tick_params(labelsize=8)
        axk.set_ylabel("φ", fontsize=8)
        axk.set_title(name, fontsize=8.5, loc="left")
        if k == len(show) - 1:
            axk.set_xlabel("band", fontsize=8)

    fig.suptitle("Which passband drives the prediction? Exact Shapley over six bands", fontsize=12)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 5: matched-budget head-to-head, dense vs sparse regime
# --------------------------------------------------------------------------- #
def _budget_panel(ax, report, title: str, refs: dict[str, tuple[str, str, str]]) -> None:
    budgets = report["budgets"]
    colors = {"uniform": MUTED, "degree": BLUE, "turning": PEAK, "hybrid": "#3fa45b"}
    for s in report["strategies"]:
        if any(s not in report["macro_f1"][str(k)] for k in budgets):
            continue  # a stale result without this strategy
        m = [report["macro_f1"][str(k)][s]["mean"] for k in budgets]
        sd = [report["macro_f1"][str(k)][s]["std"] for k in budgets]
        ax.errorbar(
            budgets, m, yerr=sd, marker="o", ms=4, lw=1.5, capsize=2.5,
            color=colors.get(s, "#777777"), label=s, zorder=3,
        )
    for name, (color, ls, label) in refs.items():
        if name in report["references"]:
            ax.axhline(report["references"][name]["mean"], color=color, ls=ls, lw=1.1,
                       label=label)
    ax.set_xlabel("node budget (cap)")
    ax.set_ylabel("macro F1")
    ax.set_xticks(budgets)
    ax.legend(fontsize=7.2, loc="lower right")
    ax.set_title(title, fontsize=10)


def fig_budget(path: Path) -> None:
    sparse = json.loads((ROOT / "results/budget_headtohead.json").read_text())
    dense_file = ROOT / "results/dense_gate.json"
    dense = json.loads(dense_file.read_text()) if dense_file.exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    _budget_panel(
        axes[1],
        sparse,
        f"PLAsTiCC: sparse (~6 points/band), {sparse['n_objects']} objects",
        {
            "event_all": ("#222222", ":", "event features, all points"),
            "hvg_all": ("#b08968", "--", "HVG descriptors, all points"),
        },
    )
    if dense is not None:
        _budget_panel(
            axes[0],
            dense,
            "Dense synthetic: 300–700 points/curve",
            {
                "event_all": ("#222222", ":", "event features, all points"),
                "binned_all": ("#7b6fd0", "--", "64-bin baseline, all points"),
            },
        )
    else:
        axes[0].axis("off")

    fig.suptitle(
        "Matched-budget sparsity: does the turning-point graph earn its keep? "
        "(mean $\\pm$ s.d. over seeds)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 6: Shapley vs necessity
# --------------------------------------------------------------------------- #
def fig_necessity(path: Path) -> None:
    report = json.loads((ROOT / "results/necessity.json").read_text())
    bands = list(report["bands"])
    shap = np.array([report["bands"][b]["shapley_mean_abs"] for b in bands])
    retr = np.array([report["bands"][b]["retrain_drop"] for b in bands])
    rho = report["spearman_shapley_vs_retrain"]["rho"]

    fig, axes = plt.subplots(
        1, 2, figsize=(11.8, 4.2), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    ax = axes[0]
    xs = np.arange(len(bands))
    ax.bar(xs - 0.19, shap / shap.sum(), 0.36, color=BLUE, label="Shapley share")
    ax.bar(xs + 0.19, retr / max(retr.sum(), 1e-12), 0.36, color=PEAK, label="retrain drop share")
    ax.set_xticks(xs, bands)
    ax.set_ylabel("share of total")
    ax.set_xlabel("passband")
    ax.legend(fontsize=8)
    ax.set_title(f"Attribution vs necessity (Spearman $\\rho$ = {rho:.2f})", fontsize=10)

    ax = axes[1]
    ax.scatter(shap, retr, s=42, color=BLUE, zorder=3)
    for b, a, c in zip(bands, shap, retr):
        ax.annotate(b, (a, c), textcoords="offset points", xytext=(4, 3), fontsize=8.5)
    ax.axhline(0, color="#999999", lw=0.7)
    ax.set_xlabel("mean |Shapley| (probability)")
    ax.set_ylabel("macro-F1 drop when retrained without band")
    ax.set_title("Rank agreement", fontsize=10)

    fig.suptitle(
        f"Band Shapley vs true necessity (baseline macro F1 {report['baseline_macro_f1']:.3f})",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 7: colour features
# --------------------------------------------------------------------------- #
def fig_color(lc, meta, path: Path) -> None:
    ablation = json.loads((ROOT / "results/color_ablation.json").read_text())
    curves = curves_multiband(
        lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
        window=150.0, seed=0,
    )
    x, _ = band_feature_matrix(curves)
    y = np.array([c.label for c in curves])
    colors = x[:, COLOR_OFFSET:COUNT_OFFSET]
    names = [f"{BAND_NAMES[i]}–{BAND_NAMES[j]}" for i, j in COLOR_PAIRS]

    fig = plt.figure(figsize=(14.5, 4.9))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[0.85, 1.6], wspace=0.28,
        left=0.07, right=0.98, top=0.84, bottom=0.19,
    )

    ax = fig.add_subplot(gs[0, 0])
    seeds = list(ablation)
    xs = np.arange(len(seeds))
    ev = [ablation[s]["events_only"] for s in seeds]
    co = [ablation[s]["with_color"] for s in seeds]
    ax.bar(xs - 0.19, ev, 0.36, color=MUTED, label="event features")
    ax.bar(xs + 0.19, co, 0.36, color=PEAK, label="+ colour & counts")
    for i, (a, b) in enumerate(zip(ev, co)):
        ax.text(i - 0.19, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.19, b + 0.02, f"{b:.2f}", ha="center", fontsize=8, weight="bold")
        ax.text(i, 0.03, f"{b - a:+.2f}", ha="center", fontsize=8, color="white")
    ax.set_xticks(xs, [f"seed {s}" for s in seeds])
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("macro F1 (band dropout)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Paired ablation: colour lifts every seed", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    means = np.vstack([np.nanmean(colors[y == c], axis=0) for c in range(len(TARGETS))])
    z = (means - np.nanmean(means, axis=0)) / (np.nanstd(means, axis=0) + 1e-9)
    vmax = float(np.nanmax(np.abs(z)))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if np.isfinite(z[i, j]) and abs(z[i, j]) > 1.2:
                ax.text(j, i, f"{z[i, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(z[i, j]) > 0.6 * vmax else "#222222")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(TARGETS)), [NAMES[t] for t in TARGETS], fontsize=8.5)
    ax.set_title("Class mean colour, z-scored per colour pair", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("z across classes", fontsize=8)

    fig.suptitle("Cross-band colour: the information per-band normalization threw away", fontsize=12)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 8: TESS dense real light
# --------------------------------------------------------------------------- #
def _load_dense(rel_path: str, n_max: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(ROOT / rel_path, delimiter=",", skiprows=1)
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > n_max:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, n_max)).astype(int))
        t, y = t[idx], y[idx]
    return t, y


def fig_tess(path: Path) -> None:
    import csv

    from quantification.selection import select

    if not (ROOT / "results/tess_gate.json").exists():
        return
    manifest = ROOT / "data/raw/tess/manifest.csv"
    if not manifest.exists():
        return
    report = json.loads((ROOT / "results/tess_gate.json").read_text())
    rows = list(csv.DictReader(manifest.open()))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    _budget_panel(
        axes[0],
        report,
        f"TESS: dense real light ({report['n_stars']} stars, {report['n_curves']} curves)",
        {
            "event_all": ("#222222", ":", "event features, all points"),
            "binned_all": ("#7b6fd0", "--", "64-bin baseline, all points"),
        },
    )
    gnn_file = ROOT / "results/gnn_tess.json"
    if gnn_file.exists():
        gnn = json.loads(gnn_file.read_text())["gnn"]
        ks = sorted(int(k) for k in gnn if int(k) > 0)  # 0 = full graph, not on this axis
        axes[0].errorbar(
            ks,
            [gnn[str(k)]["mean"] for k in ks],
            yerr=[gnn[str(k)]["std"] for k in ks],
            marker="D", ms=5, lw=0, elinewidth=1.0, capsize=2.5, color="#222222",
            label="GNN, same graphs",
        )
        axes[0].legend(fontsize=7.2, loc="lower right")

    ax = axes[1]
    row = next(
        r for r in rows
        if r["class"] == "RR Lyrae" and r["period"] and np.isfinite(float(r["period"]))
    )
    t, y = _load_dense(row["file"])
    period = float(row["period"])
    phase = (t / period) % 1.0
    bins = np.linspace(0, 1, 201)
    idx = np.clip(np.digitize(phase, bins) - 1, 0, bins.size - 2)
    grid, folded = [], []
    for b in range(bins.size - 1):
        m = idx == b
        if m.sum() >= 2:
            grid.append(0.5 * (bins[b] + bins[b + 1]))
            folded.append(float(np.median(y[m])))
    grid = np.asarray(grid)
    folded = np.asarray(folded)

    turn = select(grid, folded, 40, "turning")
    unif = select(grid, folded, 40, "uniform")
    ax.scatter(phase, y, s=1.2, color="0.78", zorder=1, rasterized=True)
    ax.plot(grid, folded, color="#333333", lw=0.9, zorder=2)
    ax.plot(grid[turn], folded[turn], "^", ms=5, color=PEAK, ls="none", zorder=4,
            label=f"turning ({turn.size})")
    ax.plot(grid[unif], folded[unif], "o", ms=4, mfc="white", mec=MUTED, mew=0.9,
            ls="none", zorder=3, label=f"uniform ({unif.size})")
    ax.set_xlabel(f"phase  (P = {period:.4f} d)")
    ax.set_ylabel("normalized flux")
    ax.set_title(f"{row['name']} ({row['gcvs_type']}), TESS sector {row['sector']}", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.suptitle(
        "Dense real light: the same gate, and what a budget buys on a folded curve",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 9: hierarchical GNN
# --------------------------------------------------------------------------- #
def fig_gnn(path: Path) -> None:
    if not (ROOT / "results/gnn.json").exists():
        return
    report = json.loads((ROOT / "results/gnn.json").read_text())
    att = np.load(ROOT / "results/gnn_attention.npz")
    class_names = report["class_names"]
    bands = report["bands"]
    colors = {"graph": BLUE, "hybrid": PEAK}

    fig = plt.figure(figsize=(14.2, 4.5))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.15, 1.0, 0.8], wspace=0.33,
        left=0.06, right=0.98, top=0.82, bottom=0.17,
    )

    ax = fig.add_subplot(gs[0, 0])
    for variant in ("graph", "hybrid"):
        run = report["variants"][variant]["runs"][0]
        ax.plot(run["history"]["val_f1"], color=colors[variant], lw=1.5, label=variant)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro F1")
    ax.legend(fontsize=8)
    ax.set_title("Validation skill during training (seed 0)", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    attn = att["attn_seed0_hybrid"]
    y = att["y_seed0_hybrid"]
    received = np.zeros((len(class_names), len(bands)))
    for c in range(len(class_names)):
        m = y == c
        if m.any():
            received[c] = attn[m].mean(axis=1).mean(axis=0)  # mean over objects, queries
    received = received / received.sum(axis=1, keepdims=True)
    im = ax.imshow(received, cmap="Blues", aspect="auto", vmin=0)
    for i in range(received.shape[0]):
        for j in range(received.shape[1]):
            ax.text(j, i, f"{received[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if received[i, j] > 0.6 * received.max() else "#222222")
    ax.set_xticks(range(len(bands)), bands, fontsize=8)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=8)
    ax.set_title("Band attention received (hybrid, seed 0)", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)

    ax = fig.add_subplot(gs[0, 2])
    labels = ["GNN\ngraph", "GNN\n+ features", "GBDT\ncolour"]
    means = [
        report["variants"]["graph"]["macro_f1"]["mean"],
        report["variants"]["hybrid"]["macro_f1"]["mean"],
        report["reference"]["colour_gbdt_mean_over_seeds"],
    ]
    per_seed = [
        report["variants"]["graph"]["macro_f1"]["per_seed"],
        report["variants"]["hybrid"]["macro_f1"]["per_seed"],
        [0.802, 0.746, 0.720],
    ]
    ax.bar(range(3), means, 0.6, color=[BLUE, PEAK, "#222222"])
    for i, (m, vals) in enumerate(zip(means, per_seed)):
        ax.scatter(np.full(len(vals), i), vals, s=12, color="white", edgecolor="#333333", zorder=3, lw=0.6)
        ax.text(i, m + 0.02, f"{m:.3f}", ha="center", fontsize=9, weight="bold")
    ax.set_xticks(range(3), labels, fontsize=8.5)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("macro F1")
    ax.set_title("900 PLAsTiCC objects, 3 seeds", fontsize=10)

    fig.suptitle(
        "Hierarchical GNN: GINE per band → band attention → head (73k–75k parameters)",
        fontsize=12,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 10: early-time classification
# --------------------------------------------------------------------------- #
def fig_early(path: Path) -> None:
    if not (ROOT / "results/early_classify.json").exists():
        return
    report = json.loads((ROOT / "results/early_classify.json").read_text())
    fracs = report["fractions"]
    xs = [100.0 * f for f in fracs]
    mean = [report["macro_f1"][str(f)]["mean"] for f in fracs]
    sd = [report["macro_f1"][str(f)]["std"] for f in fracs]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    ax.errorbar(xs, mean, yerr=sd, marker="o", ms=5, lw=1.6, capsize=3, color=PEAK)
    for x, m, f in zip(xs, mean, fracs):
        pts = report["mean_points_per_object"][str(f)]
        bands = report["mean_bands_per_object"][str(f)]
        ax.annotate(f"{pts:.0f} pts\n{bands:.1f} bands", (x, m), textcoords="offset points",
                    xytext=(6, -18), fontsize=7.5, color="#444444")
    ax.set_xlabel("fraction of the 150-day window observed (%)")
    ax.set_ylabel("macro F1 (band dropout)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 0.9)
    ax.set_title("Skill accumulates with the window", fontsize=10)

    ax = axes[1]
    per_class = report["per_class_f1_seed0"]
    for c, name in enumerate(report["class_names"]):
        vals = [per_class[str(f)][c] for f in fracs]
        ax.plot(xs, vals, marker="o", ms=3.5, lw=1.3, label=name)
    ax.set_xlabel("fraction of the window observed (%)")
    ax.set_ylabel("per-class F1 (seed 0)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.set_title("Which classes need the full window?", fontsize=10)

    fig.suptitle("Early-time classification on 900 PLAsTiCC objects (mean ± s.d., 3 seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 11: next turning-point forecast, sparse vs dense
# --------------------------------------------------------------------------- #
def _forecast_row(axes, report: dict, keys: list[str], labels: list[str], tag: str) -> None:
    xs = np.arange(len(keys))

    def bars(ax, spec, title, ylabel):
        for j, (k, name, col) in enumerate(spec):
            vals = [report["per_cut"][key]["metrics"][k]["mean"] for key in keys]
            errs = [report["per_cut"][key]["metrics"][k]["std"] for key in keys]
            ax.bar(xs + (j - 1) * 0.26, vals, 0.26, yerr=errs, capsize=2, color=col, label=name)
        ax.set_xticks(xs, labels)
        ax.set_title(f"{tag}: {title}", fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7)

    bars(
        axes[0],
        [("dt_model", "model", PEAK), ("dt_median", "median interval", MUTED),
         ("dt_persist", "persistence", "#cfcfcf")],
        "time to next event", "MAE (days), lower better",
    )
    bars(
        axes[1],
        [("dy_model", "model", PEAK), ("dy_zero", "no change", MUTED)],
        "amplitude change", "MAE, lower better",
    )
    bars(
        axes[2],
        [("kind_model", "model", PEAK), ("kind_major", "majority", MUTED),
         ("kind_flip", "flip last", "#cfcfcf")],
        "kind of next event", "accuracy, higher better",
    )


def fig_forecast(path: Path) -> None:
    if not (ROOT / "results/forecast_next.json").exists():
        return
    sparse = json.loads((ROOT / "results/forecast_next.json").read_text())
    dense_file = ROOT / "results/forecast_tess.json"
    dense = json.loads(dense_file.read_text()) if dense_file.exists() else None

    if dense is not None:
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4))
        _forecast_row(
            axes[1], dense, [str(f) for f in dense["cut_fractions"]],
            [f"{f:.0%}" for f in dense["cut_fractions"]], "TESS (dense)",
        )
        top = axes[0]
    else:
        fig, top = plt.subplots(1, 3, figsize=(13.5, 4.0))
    _forecast_row(
        top, sparse, [str(c) for c in sparse["cuts"]],
        [f"cut {c:+.0f} d" for c in sparse["cuts"]], "PLAsTiCC (sparse)",
    )

    fig.suptitle(
        "Forecasting the next turning point from the prefix (3 seeds, grouped splits)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 12: intervention audit
# --------------------------------------------------------------------------- #
def fig_audit(path: Path) -> None:
    if not (ROOT / "results/audit_interventions.json").exists():
        return
    report = json.loads((ROOT / "results/audit_interventions.json").read_text())
    names = list(report["interventions"])
    clean = report["clean"]["macro_f1"]
    f1 = [report["interventions"][n]["macro_f1"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.3})

    ax = axes[0]
    xs = np.arange(len(names) + 1)
    colors = ["#222222"] + [PEAK if v < clean - 0.02 else MUTED for v in f1]
    ax.bar(xs, [clean] + f1, 0.62, color=colors)
    for i, v in enumerate([clean] + f1):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(0.2, color="#999999", ls="--", lw=0.8)
    ax.set_xticks(xs, ["clean"] + names, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("macro F1 (no retraining)")
    ax.set_title("Interventions on the trained colour model", fontsize=10)

    ax = axes[1]
    classes = report["class_names"]
    mat = np.array(
        [report["interventions"][n]["per_class_f1"] for n in names]
    ).T - np.array(report["clean"]["per_class_f1"])[:, None]
    vmax = float(np.abs(mat).max())
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(mat[i, j]) > 0.6 * vmax else "#222222")
    ax.set_xticks(range(len(names)), names, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8.5)
    ax.set_title("Per-class F1 change vs clean", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("What does the model actually rely on? Intervention audit (900 PLAsTiCC objects)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 13: 13-class PLAsTiCC
# --------------------------------------------------------------------------- #
def fig_14class(path: Path) -> None:
    if not (ROOT / "results/stage2_14class.json").exists():
        return
    report = json.loads((ROOT / "results/stage2_14class.json").read_text())
    arrays = np.load(ROOT / "results/stage2_14class_arrays.npz")
    cm = arrays["cm"].astype(float)
    cm = cm / cm.sum(axis=1, keepdims=True)
    names = report["class_names"]

    fig, axes = plt.subplots(
        1, 2, figsize=(14.8, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.34}
    )
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0.04:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > 0.5 else "#222222")
    ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(names)), names, fontsize=7.5)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(
        f"13 classes: macro F1 {report['dropout_macro_f1']:.3f} vs chance {report['chance_macro_f1']:.3f}",
        fontsize=10,
    )
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)

    ax = axes[1]
    order = np.argsort(report["per_class_f1"])
    ax.barh(
        range(len(names)),
        [report["per_class_f1"][i] for i in order],
        color=[PEAK if report["per_class_f1"][i] > 0.3 else MUTED for i in order],
    )
    ax.set_yticks(range(len(names)), [names[i] for i in order], fontsize=8)
    ax.axvline(report["chance_macro_f1"], ls="--", color="#999999", lw=0.8)
    ax.set_xlabel("F1 (dropout model)")
    ax.set_title("Per-class F1, sorted", fontsize=10)

    fig.suptitle(
        f"All PLAsTiCC classes ({report['n_objects']} objects) - the representation extends, the rare classes collapse",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 14: cross-survey transfer
# --------------------------------------------------------------------------- #
def fig_transfer(path: Path) -> None:
    if not (ROOT / "results/transfer_survey.json").exists():
        return
    report = json.loads((ROOT / "results/transfer_survey.json").read_text())
    norm = report.get("normalized", {})
    labels = [
        "TESS\nin-survey", "Kepler\nin-survey",
        "TESS→Kepler\nzero-shot", "zero-shot\nz-scored",
        "both→Kepler\npooled", "pooled\nz-scored",
    ]
    values = [
        report["tess_cv"],
        report["kepler_cv"],
        report["tess_to_kepler"]["macro_f1_present_classes"],
        norm.get("tess_to_kepler", {}).get("macro_f1_present_classes", np.nan),
        report["both_to_kepler_cv"],
        norm.get("both_to_kepler_cv", np.nan),
    ]
    chance = report["tess_to_kepler"]["chance"]

    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    colors = [MUTED, MUTED, PEAK, PEAK, BLUE, BLUE]
    alphas = [1.0, 1.0, 1.0, 0.45, 1.0, 0.45]
    bars = ax.bar(range(len(values)), values, 0.62)
    for bar, col, alpha in zip(bars, colors, alphas):
        bar.set_color(col)
        bar.set_alpha(alpha)
    for i, v in enumerate(values):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.5, weight="bold")
    ax.axhline(chance, color="#999999", ls="--", lw=0.9, label=f"chance ({chance:.2f})")
    ax.set_xticks(range(len(labels)), labels, fontsize=7.8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("macro F1")
    ax.legend(fontsize=8)
    ax.set_title(
        f"Cross-survey transfer: TESS {report['counts']['TESS']} curves → Kepler {report['counts']['Kepler']} curves "
        "(faded = per-survey z-scored)",
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 15: Earth-light
# --------------------------------------------------------------------------- #
def fig_earth(path: Path) -> None:
    if not (ROOT / "results/earthlight_gate.json").exists():
        return
    from quantification.earthshine import simulate_planet

    report = json.loads((ROOT / "results/earthlight_gate.json").read_text())
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.27})

    ax = axes[0]
    for kind, color in (("earth-like", BLUE), ("vegetated", "#3fa45b"), ("ocean world", "#7b6fd0")):
        t, flux = simulate_planet(kind, rng)
        ax.plot(t[:96], flux[:96, 4], color=color, lw=1.1, label=f"{kind} (z)")
        ax.plot(t[:96], flux[:96, 2], color=color, lw=0.8, ls=":")
    ax.set_xlabel("days")
    ax.set_ylabel("disk-integrated flux")
    ax.legend(fontsize=7.5)
    ax.set_title("Scattered light of three planets (solid z, dotted r), first 2 days", fontsize=9.5)

    _budget_panel(
        axes[1],
        report,
        "Content recovery vs node budget",
        {"event_all": ("#222222", ":", "event features, all points")},
    )

    fig.suptitle(
        f"Earth-light in miniature: recover a planet's content from its scattered light ({len(report['classes'])} classes)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 16: patchiness - temporal content
# --------------------------------------------------------------------------- #
def fig_patchiness(path: Path) -> None:
    if not (ROOT / "results/earthlight_patchiness.json").exists():
        return
    from quantification.earthshine import simulate_planet

    report = json.loads((ROOT / "results/earthlight_patchiness.json").read_text())
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.27})

    ax = axes[0]
    for level, color, name in ((0.0, MUTED, "well-mixed"), (1.0, PEAK, "clustered")):
        t, flux = simulate_planet("earth-like", rng, patchiness=level)
        ax.plot(t[:120], flux[:120, 4], color=color, lw=1.2, label=name)
    ax.set_xlabel("days")
    ax.set_ylabel("disk-integrated flux (z band)")
    ax.legend(fontsize=8)
    ax.set_title("Same mean colour, different surface arrangement", fontsize=9.5)

    _budget_panel(
        axes[1],
        report,
        "Patchiness recovery vs node budget",
        {"event_all": ("#222222", ":", "event features, all points")},
    )

    fig.suptitle(
        "Earth-light, harder: content that colour cannot see (3 patchiness levels)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 17: full-density Earth-light GNN vs features
# --------------------------------------------------------------------------- #
def fig_earth_gnn(path: Path) -> None:
    if not (ROOT / "results/earthlight_gnn.json").exists():
        return
    report = json.loads((ROOT / "results/earthlight_gnn.json").read_text())
    tasks = [("content", "planet content\n(5 classes)"), ("patchiness", "surface patchiness\n(3 levels)")]
    xs = np.arange(len(tasks))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    gnn = [report[t]["gnn"]["mean"] for t, _ in tasks]
    feats = [report[t]["features"]["mean"] for t, _ in tasks]
    ax.bar(xs - 0.19, feats, 0.36, color=BLUE, label="event features (RF)")
    ax.bar(xs + 0.19, gnn, 0.36, color=PEAK, label=f"GNN ({report['device']})")
    for i, (g, f) in enumerate(zip(gnn, feats)):
        ax.text(i - 0.19, f + 0.015, f"{f:.3f}", ha="center", fontsize=8.5)
        ax.text(i + 0.19, g + 0.015, f"{g:.3f}", ha="center", fontsize=8.5)
        ax.axhline(report[tasks[i][0]]["chance"], xmin=0.05 + 0.45 * i, xmax=0.5 + 0.45 * i,
                   color="#999999", ls="--", lw=0.8)
    ax.set_xticks(xs, [label for _, label in tasks])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("macro F1")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(
        f"Earth-light at full density (6 x 720-point band graphs, {report['n_per_class']}/class, 3 seeds)",
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 18: Earth-light rotation-period regression
# --------------------------------------------------------------------------- #
def fig_earth_period(path: Path) -> None:
    if not (ROOT / "results/earthlight_period.json").exists():
        return
    report = json.loads((ROOT / "results/earthlight_period.json").read_text())
    models = ["gnn", "features", "naive"]
    labels = ["GNN (GPU)", "event features", "predict median"]
    colors = [PEAK, BLUE, MUTED]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.28})

    ax = axes[0]
    mae = [report[m]["mae_days"]["mean"] for m in models]
    err = [report[m]["mae_days"]["std"] for m in models]
    ax.bar(range(3), mae, 0.6, yerr=err, capsize=3, color=colors)
    for i, v in enumerate(mae):
        ax.text(i, v + 0.05, f"{v:.2f} d", ha="center", fontsize=9, weight="bold")
    ax.set_xticks(range(3), labels, fontsize=8.5)
    ax.set_ylabel("period MAE (days)")
    ax.set_title("Error in recovered rotation period", fontsize=10)

    ax = axes[1]
    for m, lab, col in zip(models, labels, colors):
        acc = report[m]["rel_err"]["mean"]
        r2 = report[m]["r2"]["mean"]
        ax.scatter([acc], [r2], s=90, color=col, label=lab, zorder=3)
        ax.annotate(f"{r2:.2f}", (acc, r2), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    ax.set_xlabel("mean relative error (lower better)")
    ax.set_ylabel("R² on log period (higher better)")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.legend(fontsize=8)
    ax.set_title("Accuracy vs explained variance", fontsize=10)

    fig.suptitle(
        "Earth-light: can the light reveal how fast the planet spins? "
        f"({report['n_curves']} curves, periods {report['period_range_days'][0]}–{report['period_range_days'][1]} d)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 19: period recovery vs the Lomb-Scargle baseline
# --------------------------------------------------------------------------- #
def fig_period_baselines(path: Path) -> None:
    ls_file = ROOT / "results/earthlight_period_ls.json"
    clean_file = ROOT / "results/earthlight_period.json"
    noisy_file = ROOT / "results/earthlight_period_0.02.json"
    if not (ls_file.exists() and clean_file.exists() and noisy_file.exists()):
        return
    ls = json.loads(ls_file.read_text())
    clean = json.loads(clean_file.read_text())
    noisy = json.loads(noisy_file.read_text())

    methods = ["GNN (GPU)", "event features", "Lomb–Scargle"]
    colors = [PEAK, BLUE, MUTED]
    rows = {
        "0.5% noise": [
            clean["gnn"]["mae_days"]["mean"],
            clean["features"]["mae_days"]["mean"],
            ls["per_noise"]["0.005"]["ls_multiband"]["mae_days"]["mean"],
        ],
        "2% noise": [
            noisy["gnn"]["mae_days"]["mean"],
            noisy["features"]["mae_days"]["mean"],
            ls["per_noise"]["0.02"]["ls_multiband"]["mae_days"]["mean"],
        ],
    }

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    xs = np.arange(len(rows))
    for j, (label, color) in enumerate(zip(methods, colors)):
        vals = [rows[k][j] for k in rows]
        ax.bar(xs + (j - 1) * 0.26, vals, 0.26, color=color, label=label)
        for i, v in enumerate(vals):
            ax.text(xs[i] + (j - 1) * 0.26, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs, list(rows))
    ax.set_ylabel("period MAE (days)")
    ax.set_title("Rotation-period recovery against the field's standard baseline", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 20: real-data period check against catalogues
# --------------------------------------------------------------------------- #
def fig_period_real(path: Path) -> None:
    f = ROOT / "results/tess_period_check.json"
    if not f.exists():
        return
    report = json.loads(f.read_text())
    res = report["results"]
    classes = sorted({r["class"] for r in res})
    colors = {c: col for c, col in zip(classes, ["#7b6fd0", "#3fa45b", "#d1495b", "#e08a2e", "#9b2226"])}

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    xs = [r["catalog"] for r in res]
    ys = [r["found"] for r in res]
    for c in classes:
        m = [i for i, r in enumerate(res) if r["class"] == c]
        ax.scatter([xs[i] for i in m], [ys[i] for i in m], s=34, label=c,
                   color=colors[c], alpha=0.85, edgecolor="white", lw=0.4)
    lim = [min(xs + ys) * 0.8, max(xs + ys) * 1.2]
    ax.plot(lim, lim, color="#333333", lw=1.0, label="perfect")
    ax.plot(lim, [v / 2 for v in lim], color="#999999", lw=0.8, ls="--", label="P/2")
    ax.plot(lim, [v * 2 for v in lim], color="#999999", lw=0.8, ls=":", label="2P")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("catalogued period (days)")
    ax.set_ylabel("Lomb–Scargle period from TESS (days)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.set_title(
        f"Real TESS: {report['frac_within_5pct_direct']:.0%} within 5% of the catalogue, "
        f"{report['frac_at_harmonic']:.0%} at a harmonic",
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 21: period recovery with time-variable clouds
# --------------------------------------------------------------------------- #
def fig_period_clouds(path: Path) -> None:
    cloud_ls = ROOT / "results/earthlight_period_ls_cloud0.3.json"
    cloud_models = ROOT / "results/earthlight_period_0.02_cloud0.3.json"
    if not (cloud_ls.exists() and cloud_models.exists()):
        return
    ls = json.loads(cloud_ls.read_text())
    mod = json.loads(cloud_models.read_text())
    clean_ls = json.loads((ROOT / "results/earthlight_period_ls.json").read_text())
    clean_mod = json.loads((ROOT / "results/earthlight_period_0.02.json").read_text())

    rows = {
        "no clouds": [
            clean_mod["gnn"]["mae_days"]["mean"],
            clean_mod["features"]["mae_days"]["mean"],
            clean_ls["per_noise"]["0.02"]["ls_multiband"]["mae_days"]["mean"],
        ],
        "daily clouds (30%)": [
            mod["gnn"]["mae_days"]["mean"],
            mod["features"]["mae_days"]["mean"],
            ls["per_noise"]["0.02"]["ls_multiband"]["mae_days"]["mean"],
        ],
    }
    methods = ["GNN (GPU)", "event features", "Lomb–Scargle"]
    colors = [PEAK, BLUE, MUTED]

    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    xs = np.arange(len(rows))
    for j, (label, color) in enumerate(zip(methods, colors)):
        vals = [rows[k][j] for k in rows]
        ax.bar(xs + (j - 1) * 0.26, vals, 0.26, color=color, label=label)
        for i, v in enumerate(vals):
            ax.text(xs[i] + (j - 1) * 0.26, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs, list(rows))
    ax.set_ylabel("period MAE (days)")
    ax.set_title("Rotation-period recovery at 2% noise, with and without changing clouds", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 22: harmonic/alias-aware period selection, before vs after
# --------------------------------------------------------------------------- #
def fig_period_improved(path: Path) -> None:
    f = ROOT / "results/tess_period_improved.json"
    if not f.exists():
        return
    report = json.loads(f.read_text())
    rows = report["rows"]
    classes = sorted({r["class"] for r in rows})

    def ok(x, key):
        return abs(x[key] - 1) < 0.05

    labels = ["all"] + classes
    before, after, counts = [], [], []
    for lab in labels:
        sub = rows if lab == "all" else [r for r in rows if r["class"] == lab]
        before.append(np.mean([ok(r, "ratio_ls") for r in sub]) if sub else np.nan)
        after.append(np.mean([ok(r, "ratio_sel") for r in sub]) if sub else np.nan)
        counts.append(len(sub))

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    xs = np.arange(len(labels))
    ax.bar(xs - 0.19, before, 0.36, color=MUTED, label="periodogram peak")
    ax.bar(xs + 0.19, after, 0.36, color=PEAK, label="harmonic + alias fix")
    for i, (b, a, n) in enumerate(zip(before, after, counts)):
        if np.isfinite(b):
            ax.text(i - 0.19, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.19, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i, 0.02, f"n={n}", ha="center", fontsize=7, color="white")
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction within 5% of the catalogue")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(
        "Real TESS period recovery: periodogram peak vs harmonic/alias-aware selection",
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 23: probabilistic period selection
# --------------------------------------------------------------------------- #
def fig_period_posterior(path: Path) -> None:
    f = ROOT / "results/tess_period_posterior.json"
    if not f.exists():
        return
    report = json.loads(f.read_text())
    rows = report["rows"]

    fig = plt.figure(figsize=(14.0, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.15], wspace=0.32,
                          left=0.06, right=0.98, top=0.82, bottom=0.18)

    # (a) accuracy
    ax = fig.add_subplot(gs[0])
    labels = ["periodogram\npeak", "posterior\nargmax", "posterior\ntop-2"]
    allv = [report["ls_within_5pct"], report["posterior_within_5pct"], report["top2_within_5pct"]]
    recv = [report["ls_within_5pct_recoverable"], report["posterior_within_5pct_recoverable"],
            report["top2_within_5pct_recoverable"]]
    xs = np.arange(3)
    ax.bar(xs - 0.19, allv, 0.36, color=MUTED, label="all curves")
    ax.bar(xs + 0.19, recv, 0.36, color=PEAK, label="recoverable")
    for i, (a, r) in enumerate(zip(allv, recv)):
        ax.text(i - 0.19, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.19, r + 0.02, f"{r:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs, labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("within 5% of the catalogue")
    ax.legend(fontsize=7.5)
    ax.set_title("Point accuracy", fontsize=10)

    # (b) calibration
    ax = fig.add_subplot(gs[1])
    cal = [c for c in report["calibration"] if c["n"] > 0]
    mids = [0.5 * (c["bin"][0] + c["bin"][1]) for c in cal]
    acc = [c["accuracy"] for c in cal]
    sizes = [max(18, 6 * c["n"]) for c in cal]
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.9, ls="--", label="perfect")
    ax.scatter(mids, acc, s=sizes, color=BLUE, zorder=3)
    for c, m, a in zip(cal, mids, acc):
        ax.annotate(f"n={c['n']}", (m, a), textcoords="offset points", xytext=(6, -10), fontsize=7)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("stated confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_title("Is the confidence calibrated?", fontsize=10)
    ax.legend(fontsize=7.5)

    # (c) example posterior: the highest-confidence wrong curve
    ax = fig.add_subplot(gs[2])
    wrong = [x for x in rows if not x["ok_post"]]
    pick = max(wrong, key=lambda z: z["prob"]) if wrong else rows[0]
    post = pick.get("top_candidates")
    ax.barh([0], [0], color="white")
    if post:
        names = [f"{p:.3g} d" for p, _ in post]
        probs = [q for _, q in post]
        ax.barh(range(len(post)), probs, color=[PEAK if abs(p / pick["catalog"] - 1) < 0.05 else BLUE
                                                for p, _ in post])
        ax.set_yticks(range(len(post)), names, fontsize=8)
        ax.invert_yaxis()
    ax.set_xlabel("posterior probability")
    ax.set_title(
        f"Example: {pick['name']} (catalogue {pick['catalog']:.2f} d)", fontsize=9.5
    )

    fig.suptitle(
        f"Probabilistic period selection on {report['n_curves']} real TESS curves "
        f"(P, P/2, 2P, daily aliases)", fontsize=12,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 24: generative period model vs the alternatives
# --------------------------------------------------------------------------- #
def fig_period_generative(path: Path) -> None:
    gen_file = ROOT / "results/tess_period_generative.json"
    post_file = ROOT / "results/tess_period_posterior.json"
    imp_file = ROOT / "results/tess_period_improved.json"
    if not (gen_file.exists() and post_file.exists()):
        return
    gen = json.loads(gen_file.read_text())
    post = json.loads(post_file.read_text())
    imp = json.loads(imp_file.read_text()) if imp_file.exists() else None

    labels = ["periodogram\npeak", "posterior\n(residual BIC)", "generative\n(harmonic)"]
    vals = [gen["ls_within_5pct"], post["posterior_within_5pct"], gen["generative_within_5pct"]]
    if imp is not None:
        labels.append("physical\nrule")
        vals.append(imp["selected_within_5pct"])
    colors = [MUTED, BLUE, PEAK, "#3fa45b"][: len(vals)]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.3})

    ax = axes[0]
    ax.bar(range(len(vals)), vals, 0.6, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, weight="bold")
    ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("within 5% of the catalogue (all 103 curves)")
    ax.set_title("Real TESS: point accuracy", fontsize=10)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=0.9, label="perfect")
    for rep, name, col in ((post, "residual BIC", BLUE), (gen, "generative", PEAK)):
        cal = [c for c in rep["calibration"] if c["n"] > 0]
        mids = [0.5 * (c["bin"][0] + c["bin"][1]) for c in cal]
        acc = [c["accuracy"] for c in cal]
        sizes = [max(18, 5 * c["n"]) for c in cal]
        ax.scatter(mids, acc, s=sizes, color=col, label=name, zorder=3)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("stated confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_title("Both posteriors are overconfident", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Period selection on real TESS: the generative model helps a little, the physical rule still wins",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 25: multi-scale persistence graph
# --------------------------------------------------------------------------- #
def fig_scalegraph(path: Path) -> None:
    import csv

    from quantification.scalegraph import SCALES_DAYS, build_scale_graph

    man = ROOT / "data/raw/kepler/manifest.csv"
    if not man.exists():
        man = ROOT / "data/raw/tess/manifest.csv"
    if not man.exists():
        return
    rows = list(csv.DictReader(man.open()))

    # choose the curve with the most coarse-scale structure. TESS sectors are
    # 27 days, so an 8-16 day scale has little to smooth; Kepler quarters (~90 d)
    # actually show layering.
    best = None
    for r in rows[:120]:
        try:
            data = np.loadtxt(ROOT / r["file"], delimiter=",", skiprows=1)
        except Exception:  # noqa: BLE001
            continue
        t, y = data[:, 0], data[:, 1]
        order = np.argsort(t)
        t, y = t[order], y[order]
        if t.size < 60:
            continue
        # longest contiguous segment: quarters and sectors have multi-day gaps
        dt = np.diff(t)
        med = float(np.median(dt)) if dt.size else 1.0
        breaks = np.nonzero(dt > max(5.0, 20.0 * med))[0]
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks + 1, [t.size]])
        k = int(np.argmax(ends - starts))
        t, y = t[starts[k]: ends[k]], y[starts[k]: ends[k]]
        if t.size < 60:
            continue
        if t.size > 1500:
            idx = np.unique(np.round(np.linspace(0, t.size - 1, 1500)).astype(int))
            t, y = t[idx], y[idx]
        g = build_scale_graph(t, y)
        n0 = int((g.node_scale == 0).sum())
        coarse = int((g.node_scale >= 3).sum())
        score = coarse * 12 - abs(n0 - 220) / 8.0
        if best is None or score > best[0]:
            best = (score, r, t, y)
    if best is None:
        return
    _, row, t, y = best
    t = t - t.min()
    g = build_scale_graph(t, y)

    fig = plt.figure(figsize=(14.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1.0], wspace=0.22,
                          left=0.055, right=0.98, top=0.84, bottom=0.12)

    ax = fig.add_subplot(gs[0])
    amp = 0.9
    for si, scale in enumerate(SCALES_DAYS):
        offset = si * 2.2
        ys = g.smoothed[si]
        ax.plot(t, amp * ys + offset, color="0.80", lw=0.8, zorder=1)
        m = g.node_scale == si
        for kind, marker, color in ((0, "^", PEAK), (1, "v", TROUGH)):
            mm = m & (g.node_kind == kind)
            ax.scatter(g.node_t[mm], amp * g.node_y[mm] + offset, marker=marker,
                       s=14 + 6 * g.node_persistence[mm], color=color, zorder=3,
                       edgecolor="white", linewidth=0.3)
        ax.text(t.min(), offset + 0.55, f"{scale:g} d", fontsize=7.5, color="#555555")
    for u, v, kind in g.persistence_edges():
        ax.plot([g.node_t[u], g.node_t[v]],
                [amp * g.node_y[u] + 2.2 * g.node_scale[u],
                 amp * g.node_y[v] + 2.2 * g.node_scale[v]],
                color=BLUE, lw=0.5, alpha=0.45, zorder=2)
    ax.set_yticks([])
    ax.set_xlabel("days from start of the series")
    ax.set_title(
        f"Multi-scale persistence graph: {row['name']} ({row['gcvs_type']}), "
        f"baseline {float(t.max() - t.min()):.0f} d",
        fontsize=9.5,
    )
    for s in ax.spines.values():
        s.set_visible(False)

    ax = fig.add_subplot(gs[1])
    f = ROOT / "results/scalegraph_tess.json"
    if f.exists():
        rep = json.loads(f.read_text())
        names = ["events", "scale", "both"]
        vals = [rep["results"][n]["mean"] for n in names]
        errs = [rep["results"][n]["std"] for n in names]
        ax.bar(range(3), vals, 0.6, yerr=errs, capsize=3, color=[MUTED, PEAK, BLUE])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_xticks(range(3), ["single-scale\nevents", "multi-scale\ngraph", "both"], fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("macro F1 (grouped CV)")
        ax.set_title("Dense TESS, four classes", fontsize=9.5)
    else:
        ax.axis("off")

    fig.suptitle("A graph built for light curves: turning points across smoothing scales", fontsize=12)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 26: invariance gate
# --------------------------------------------------------------------------- #
def fig_invariance(path: Path) -> None:
    f = ROOT / "results/invariance_report.json"
    if not f.exists():
        return
    rep = json.loads(f.read_text())
    sets = list(rep["sets"])
    transforms = list(rep["sets"][sets[0]]["per_transform"])
    short = {
        "time_dilation_x2": "time ×2",
        "time_compression_x0.37": "time ×0.37",
        "time_shift_+137d": "time shift",
        "amplitude_1000x+50": "flux ×1000",
        "amplitude_0.001x": "flux ×0.001",
        "decimate_every_2nd": "decimate ½",
        "repeat_each_point": "duplicate pts",
    }
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    width = 0.8 / len(sets)
    for j, name in enumerate(sets):
        vals, tols = [], []
        for tr in transforms:
            d = rep["sets"][name]["per_transform"][tr]
            vals.append(max(d["worst_relative_deviation"], 1e-16))
            tols.append(d["tolerance"])
        xs = np.arange(len(transforms)) + (j - (len(sets) - 1) / 2) * width
        ax.bar(xs, vals, width, label=name)
    ax.set_yscale("log")
    ax.axhline(1e-6, color="#333333", ls="--", lw=0.8, label="exact tolerance")
    ax.axhline(0.25, color="#999999", ls=":", lw=0.8, label="sampling tolerance")
    ax.set_xticks(range(len(transforms)), [short.get(t, t) for t in transforms], fontsize=8)
    ax.set_ylabel("worst relative deviation (log)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.set_title(
        "Invariance gate: deviation of each representation under physical symmetries",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 27: representation ladder on dense TESS
# --------------------------------------------------------------------------- #
def fig_repr_ladder(path: Path) -> None:
    files = {
        "single-scale\nevents": ROOT / "results/scalegraph_tess.json",
        "event\ntransformer": ROOT / "results/event_transformer_tess.json",
        "multi-scale\ngraph": ROOT / "results/scalegraph_tess.json",
    }
    if not all(f.exists() for f in files.values()):
        return
    sg = json.loads((ROOT / "results/scalegraph_tess.json").read_text())
    tr = json.loads((ROOT / "results/event_transformer_tess.json").read_text())
    labels = ["single-scale\nevents", "event\ntransformer", "JEPA\npretrained", "multi-scale\ngraph"]
    vals = [sg["results"]["events"]["mean"], tr["macro_f1"]["mean"], np.nan, sg["results"]["scale"]["mean"]]
    errs = [sg["results"]["events"]["std"], tr["macro_f1"]["std"], 0.0, sg["results"]["scale"]["std"]]
    jepa = ROOT / "results/jepa_tess.json"
    if jepa.exists():
        jp = json.loads(jepa.read_text())
        vals[2] = jp["jepa_finetuned_macro_f1"]["mean"]
        errs[2] = jp["jepa_finetuned_macro_f1"]["std"]
    else:
        labels.pop(2)
        vals.pop(2)
        errs.pop(2)

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    colors = [MUTED, PEAK, "#3fa45b", BLUE][: len(vals)]
    ax.bar(range(len(vals)), vals, 0.6, yerr=errs, capsize=3, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9, weight="bold")
    ax.set_xticks(range(len(vals)), labels[: len(vals)], fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("macro F1 (grouped CV, 4 classes)")
    ax.set_title(
        "Dense TESS: reading the events directly vs summarising them",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 28: low-budget claim with star-level bootstrap
# --------------------------------------------------------------------------- #
def fig_lowbudget(path: Path) -> None:
    f = ROOT / "results/lowbudget_claim.json"
    if not f.exists():
        return
    rep = json.loads(f.read_text())
    budgets = rep["budgets"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.28})

    ax = axes[0]
    xs = np.arange(len(budgets))
    for j, (label, color) in enumerate((("turning", PEAK), ("uniform", MUTED))):
        vals, los, his = [], [], []
        for k in budgets:
            c = rep["conditions"][f"{label}_{k}"]
            vals.append(c["mean"])
            los.append(c["mean"] - c["ci95"][0])
            his.append(c["ci95"][1] - c["mean"])
        ax.bar(xs + (j - 0.5) * 0.38, vals, 0.38, color=color, label=label)
        ax.errorbar(xs + (j - 0.5) * 0.38, vals, yerr=[los, his], color="#222222",
                    capsize=2.5, lw=1.0, fmt="none")
    full = rep["conditions"]["full"]
    ax.axhline(full["mean"], color="#222222", ls=":", lw=1.0, label=f"full curve {full['mean']:.3f}")
    ax.set_xticks(xs, [f"{k}" for k in budgets])
    ax.set_xlabel("node budget per curve")
    ax.set_ylabel("macro F1 (bootstrap mean, 95% CI)")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=7.5)
    ax.set_title("Turning vs uniform at equal budget", fontsize=10)

    ax = axes[1]
    for k, color in zip(budgets, (PEAK, BLUE, MUTED)):
        d = rep["differences"][str(k)]
        ax.errorbar([k], [d["mean_difference"]],
                    yerr=[[d["mean_difference"] - d["ci95"][0]], [d["ci95"][1] - d["mean_difference"]]],
                    marker="o", ms=6, capsize=4, color=color, lw=1.4)
        ax.text(k + 1.0, d["mean_difference"], f"{d['mean_difference']:+.3f} "
                f"[{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]", fontsize=8, va="center")
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xlim(0, max(budgets) + 6)
    ax.set_xticks(budgets)
    ax.set_xlabel("node budget")
    ax.set_ylabel("turning − uniform (macro F1)")
    ax.set_title("Paired differences with 95% CI (star bootstrap)", fontsize=10)

    fig.suptitle(
        f"Low-budget claim: {rep['protocol']['bootstrap_replicates']} star-level bootstrap replicates, "
        f"{rep['protocol']['n_curves']} curves from {rep['protocol']['n_stars']} stars",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 29: C1a replication - TESS vs dense synthetic vs Kepler
# --------------------------------------------------------------------------- #
def fig_claim_replication(path: Path) -> None:
    sources = [
        ("results/lowbudget_claim.json", "real TESS (111 stars)", PEAK),
        ("results/lowbudget_claim_synth.json", "dense synthetic (800 curves)", BLUE),
        ("results/lowbudget_claim_kepler.json", "Kepler quarters (real)", "#3fa45b"),
        ("results/lowbudget_claim_kepler_wide.json", "Kepler wide field (real)", "#a560c0"),
        ("results/lowbudget_claim_kepler_eb.json", "Kepler EB morphology (real)", "#c06a3a"),
    ]
    loaded = [(json.loads((ROOT / f).read_text()), label, color)
              for f, label, color in sources if (ROOT / f).exists()]
    if not loaded:
        return

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    xs = np.arange(2)
    width = 0.8 / len(loaded)
    for j, (rep, label, color) in enumerate(loaded):
        means, lo, hi = [], [], []
        for k in ("10", "20"):
            if k not in rep["differences"]:
                means.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                continue
            d = rep["differences"][k]
            means.append(d["mean_difference"])
            lo.append(d["mean_difference"] - d["ci95"][0])
            hi.append(d["ci95"][1] - d["mean_difference"])
        offset = (j - (len(loaded) - 1) / 2) * width
        ax.bar(xs + offset, means, width, color=color, label=label)
        ax.errorbar(xs + offset, means, yerr=[lo, hi], color="#222222",
                    capsize=3, lw=1.0, fmt="none")
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xticks(xs, ["budget 10", "budget 20"])
    ax.set_ylabel("turning − uniform (macro F1, 95% CI)")
    ax.legend(fontsize=7.5)
    ax.set_title(
        "Low-budget claim replication across two surveys and synthetic curves",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 30: why the EB null happens, and the phase-spread repair
# --------------------------------------------------------------------------- #
def fig_eb_phase_diagnosis(path: Path) -> None:
    src = ROOT / "results/eb_null_diagnosis.json"
    if not src.exists():
        return
    d = json.loads(src.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    colors = {"turning": PEAK, "uniform": BLUE, "phase": "#3fa45b"}
    budgets = [10, 40]

    ax = axes[0]
    for name, color in colors.items():
        vals = [d["conditions"][f"{name}_{k}"]["mean"] for k in budgets]
        ax.plot(budgets, vals, "o-", color=color, label=name, lw=1.8)
    full = d["conditions"]["full"]["mean"]
    ax.axhline(full, color=INK, ls="--", lw=1.0, label=f"full curve ({full:.3f})")
    ax.set_xticks(budgets)
    ax.set_xlabel("nodes per curve")
    ax.set_ylabel("macro F1 (30 bootstrap reps)")
    ax.set_title("EB morphology: extrema plateau, phase-spread keeps gaining")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    xs = np.arange(2)
    for j, (name, color) in enumerate(colors.items()):
        vals = [d["coverage"][f"{name}_{k}"]["dip_phase_bins"] for k in budgets]
        ax.bar(xs + (j - 1) * 0.26, vals, 0.26, color=color, label=name)
    ax.set_xticks(xs, [f"{k} nodes" for k in budgets])
    ax.set_ylabel("distinct orbital phases with a dip")
    ax.set_title("Same dips, more orbital phases")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 31: does the phase repair generalize to a second real survey?
# --------------------------------------------------------------------------- #
def fig_phase_generalization(path: Path) -> None:
    eb_path = ROOT / "results/lowbudget_claim_eb_phase.json"
    tess_path = ROOT / "results/lowbudget_claim_tess_phase.json"
    if not (eb_path.exists() and tess_path.exists()):
        return
    sources = [
        (json.loads(eb_path.read_text()), (10, 20, 40), "Kepler EB morphology (524 stars)"),
        (json.loads(tess_path.read_text()), (10, 20), "TESS variable stars (105 stars)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    for ax, (rep, budgets, title) in zip(axes, sources):
        xs = np.arange(len(budgets))
        for j, (key, color, label) in enumerate(
            (("phase_minus_uniform", BLUE, "phase − uniform"),
             ("phase_minus_turning", PEAK, "phase − turning"))
        ):
            means, lo, hi = [], [], []
            for k in budgets:
                d = rep["differences"][f"{key}_{k}"]
                means.append(d["mean_difference"])
                lo.append(d["mean_difference"] - d["ci95"][0])
                hi.append(d["ci95"][1] - d["mean_difference"])
            off = (j - 0.5) * 0.38
            ax.bar(xs + off, means, 0.38, color=color, label=label)
            ax.errorbar(xs + off, means, yerr=[lo, hi], color=INK,
                        capsize=3, lw=1.0, fmt="none")
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks(xs, [f"{k} nodes" for k in budgets])
        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel("paired macro F1 difference (95% CI)")
    fig.suptitle("Phase-spread repair: large on EBs, neutral on TESS", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 32: the phase selector under four period conditions (EB, 10 nodes)
# --------------------------------------------------------------------------- #
def fig_phase_periods(path: Path) -> None:
    est_src = ROOT / "results/phase_estimated_period.json"
    ctrl_src = ROOT / "results/phase_period_control.json"
    if not (est_src.exists() and ctrl_src.exists()):
        return
    est = json.loads(est_src.read_text())["conditions"]
    ctrl = json.loads(ctrl_src.read_text())["conditions"]
    items = [
        ("uniform", est["uniform"], MUTED),
        ("phase, shuffled period", ctrl["phase_shuffled"], PEAK),
        ("phase, catalog period", est["phase_catalog"], BLUE),
        ("phase, estimated period", est["phase_estimated"], "#3fa45b"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ys = np.arange(len(items))
    means = [v["mean"] for _, v, _ in items]
    lo = [v["mean"] - v["ci95"][0] for _, v, _ in items]
    hi = [v["ci95"][1] - v["mean"] for _, v, _ in items]
    ax.barh(ys, means, color=[c for _, _, c in items], height=0.6)
    ax.errorbar(means, ys, xerr=[lo, hi], color=INK, capsize=3, lw=1.0, fmt="none")
    ax.set_yticks(ys, [name for name, _, _ in items])
    ax.invert_yaxis()
    ax.set_xlabel("macro F1 at 10 nodes (95% CI), Kepler EB morphology")
    ax.set_title("The repair needs a coherent fold, not the catalog period",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 33: phase-aware budget sweep - how low can the budget go?
# --------------------------------------------------------------------------- #
def fig_phase_budget_sweep(path: Path) -> None:
    src = ROOT / "results/phase_budget_sweep.json"
    if not src.exists():
        return
    d = json.loads(src.read_text())
    budgets = d["budgets"]
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for name, color in (("phase", "#3fa45b"), ("uniform", BLUE)):
        means = [d["conditions"][f"{name}_{k}"]["mean"] for k in budgets]
        lo = [d["conditions"][f"{name}_{k}"]["mean"]
              - d["conditions"][f"{name}_{k}"]["ci95"][0] for k in budgets]
        hi = [d["conditions"][f"{name}_{k}"]["ci95"][1]
              - d["conditions"][f"{name}_{k}"]["mean"] for k in budgets]
        ax.errorbar(budgets, means, yerr=[lo, hi], fmt="o-", color=color,
                    label=name, capsize=3, lw=1.6)
    full = d["conditions"]["full"]["mean"]
    ax.axhline(full, color=INK, ls="--", lw=1.0, label=f"full curve ({full:.3f})")
    ax.set_xscale("log")
    ax.set_xticks(budgets, [str(k) for k in budgets])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("nodes per curve")
    ax.set_ylabel("macro F1 (95% CI, 30 replicates)")
    ax.set_title("Kepler EB morphology: phase-aware budget sweep")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    style()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    examples = {
        t: example_curve(lc, meta, t, object_id=CURATED.get(t)) for t in CURATED
    }
    out = ROOT / "results"
    fig_bands(examples, out / "fig_bands.png")
    fig_pipeline(examples[90], "SN Ia", out / "fig_pipeline.png")
    fig_performance(out / "fig_performance.png")
    fig_attribution(out / "fig_attribution.png")
    fig_budget(out / "fig_budget.png")
    fig_necessity(out / "fig_necessity.png")
    fig_color(lc, meta, out / "fig_color.png")
    fig_tess(out / "fig_tess.png")
    fig_gnn(out / "fig_gnn.png")
    fig_early(out / "fig_early.png")
    fig_forecast(out / "fig_forecast.png")
    fig_audit(out / "fig_audit.png")
    fig_14class(out / "fig_14class.png")
    fig_transfer(out / "fig_transfer.png")
    fig_earth(out / "fig_earth.png")
    fig_patchiness(out / "fig_patchiness.png")
    fig_earth_gnn(out / "fig_earth_gnn.png")
    fig_earth_period(out / "fig_earth_period.png")
    fig_period_baselines(out / "fig_period_baselines.png")
    fig_period_real(out / "fig_period_real.png")
    fig_period_clouds(out / "fig_period_clouds.png")
    fig_period_improved(out / "fig_period_improved.png")
    fig_period_posterior(out / "fig_period_posterior.png")
    fig_period_generative(out / "fig_period_generative.png")
    fig_scalegraph(out / "fig_scalegraph.png")
    fig_invariance(out / "fig_invariance.png")
    fig_repr_ladder(out / "fig_repr_ladder.png")
    fig_lowbudget(out / "fig_lowbudget.png")
    fig_claim_replication(out / "fig_claim_replication.png")
    fig_eb_phase_diagnosis(out / "fig_eb_phase_diagnosis.png")
    fig_phase_generalization(out / "fig_phase_generalization.png")
    fig_phase_periods(out / "fig_phase_periods.png")
    fig_phase_budget_sweep(out / "fig_phase_budget_sweep.png")
    print("wrote", ", ".join(str(p) for p in sorted(out.glob("fig_*.png"))))


if __name__ == "__main__":
    main()
