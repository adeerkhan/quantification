#!/usr/bin/env python3
"""LYNX-ECG-style figures, translated to light curves.

LYNX's visuals are not result panels; they explain the object and the method:

  results/lynx_pipeline.png   schematic: curve -> turning points -> graph -> model
  results/lynx_objects.png    one row per class: full curve, nodes, visibility graph
  results/lynx_audit.png      what deletion and band removal do to one prediction

These are illustrations of the representation, built from real PLAsTiCC objects.

Usage:  uv run python scripts/lynx_figures.py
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

from quantification.multiband import BAND_NAMES, BANDS, MultiCurve, curves_multiband
from quantification.plasticc import load_training
from quantification.quantify import quantify

TARGETS = [90, 42, 16, 92, 88]
NAMES = {90: "SN Ia", 42: "AGN", 16: "RR Lyr", 92: "SN II", 88: "Microlensing"}
CURATED = {90: 178664, 88: 206141, 42: 121440}
INK = "#222222"
MUTED = "#8a8a8a"
PEAK = "#d1495b"
TROUGH = "#00798c"
BLUE = "#2a6fdb"
BAND_COLORS = {0: "#7b6fd0", 1: "#3fa45b", 2: "#d1495b", 3: "#e08a2e", 4: "#9b2226", 5: "#6b4c3b"}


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


def example(lc, meta, target: int, object_id: int | None = None) -> MultiCurve:
    ids = set(meta.loc[meta["true_target"] == target, "object_id"])
    sub = lc[(lc.detected_bool == 1) & (lc["object_id"].isin(ids))]
    if object_id is not None and (sub["object_id"] == object_id).any():
        g = sub[sub["object_id"] == object_id]
    else:
        g = sub[sub["object_id"] == int(sub["object_id"].iloc[0])]
    t0 = float(g["mjd"].min())
    bands = {}
    for b in BANDS:
        gb = g[g["passband"] == b]
        if len(gb) >= 3:
            bands[b] = (
                gb["mjd"].to_numpy(float) - t0,
                gb["flux"].to_numpy(float),
            )
    return MultiCurve(int(g["object_id"].iloc[0]), TARGETS.index(target), bands)


# --------------------------------------------------------------------------- #
# 1. pipeline schematic, LYNX style: a curve, its nodes, its graph, the model
# --------------------------------------------------------------------------- #
def pipeline(mc: MultiCurve, name: str, path: Path) -> None:
    band = 2 if 2 in mc.bands else next(iter(mc.bands))
    t, y = mc.bands[band]
    qc = quantify(t, y)
    kinds = np.asarray(qc.kind)
    sig = np.isin(kinds, ("peak", "trough"))

    fig = plt.figure(figsize=(14.5, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.24,
                          left=0.05, right=0.985, top=0.88, bottom=0.06)

    # (a) raw curve
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(qc.sample_t, qc.sample_y, "-o", ms=2.4, lw=0.7, color="#444444")
    ax.set_title("(a) detections, one passband", loc="left", fontsize=10)
    ax.set_xlabel("days since first detection")
    ax.set_ylabel("normalized flux")

    # (b) turning points kept
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(qc.sample_t, qc.sample_y, color="0.82", lw=0.8)
    ax.plot(qc.sample_t, qc.sample_y, ".", ms=2.4, color="#999999")
    ax.plot(qc.t[kinds == "peak"], qc.y[kinds == "peak"], "^", ms=6, color=PEAK, ls="none")
    ax.plot(qc.t[kinds == "trough"], qc.y[kinds == "trough"], "v", ms=6, color=TROUGH, ls="none")
    sup = kinds == "support"
    if sup.any():
        ax.plot(qc.t[sup], qc.y[sup], "o", ms=3, mfc="white", mec=MUTED, ls="none")
    ax.set_title("(b) turning points + support nodes", loc="left", fontsize=10)
    ax.set_xlabel("days since first detection")

    # (c) visibility graph
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(qc.sample_t, qc.sample_y, color="0.9", lw=0.6)
    for i, j in qc.edges:
        ax.plot([qc.t[i], qc.t[j]], [qc.y[i], qc.y[j]], color=BLUE, lw=0.5, alpha=0.3)
    ax.plot(qc.t[sig], qc.y[sig], "o", ms=4.2, color=BLUE, zorder=4)
    ax.set_title(f"(c) natural visibility graph ({qc.n_nodes} nodes, {qc.n_edges} edges)",
                 loc="left", fontsize=10)
    ax.set_xlabel("days since first detection")

    # (d) schematic, band channels -> graph network -> classes
    ax = fig.add_subplot(gs[1, :])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014",
                                    transform=ax.transAxes, facecolor=fc, edgecolor="#666666", lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, transform=ax.transAxes, ha="center", va="center", fontsize=9)

    def arrow(x0, x1, y=0.5):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), transform=ax.transAxes,
                                     arrowstyle="-|>", mutation_scale=11, lw=0.9, color="#666666",
                                     shrinkA=0, shrinkB=0))

    ax.text(0.005, 0.95, "(d) six passbands as channels", transform=ax.transAxes,
            fontsize=10, va="top", color="#333333")
    for k, b in enumerate(BANDS):
        y = 0.78 - k * 0.13
        color = BAND_COLORS[b]
        ax.add_patch(FancyBboxPatch((0.02, y), 0.10, 0.09, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    transform=ax.transAxes, facecolor=color, edgecolor="none", alpha=0.85))
        ax.text(0.07, y + 0.045, BAND_NAMES[b], transform=ax.transAxes, ha="center", va="center",
                fontsize=9, color="white")
    arrow(0.125, 0.165, y=0.45)
    box(0.165, 0.33, 0.15, 0.24, "GINE\nper band\ngraph", "#eef3fb")
    arrow(0.315, 0.355, y=0.45)
    box(0.355, 0.33, 0.15, 0.24, "band\ntokens\n+ colour", "#f5f0e8")
    arrow(0.505, 0.545, y=0.45)
    box(0.545, 0.33, 0.15, 0.24, "attention\nacross\nbands", "#eef3fb")
    arrow(0.695, 0.735, y=0.45)
    box(0.735, 0.33, 0.15, 0.24, "MLP\nhead", "#e9f2ea")
    for k in range(5):
        y = 0.73 - k * 0.13
        ax.add_patch(FancyBboxPatch((0.90, y), 0.085, 0.09, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    transform=ax.transAxes, facecolor="#f7f7f7", edgecolor="#999999", lw=0.7))
        ax.text(0.9425, y + 0.045, list(NAMES.values())[k], transform=ax.transAxes,
                ha="center", va="center", fontsize=7.5)

    fig.suptitle(f"Light-curve quantification, LYNX style - PLAsTiCC object {mc.object_id} ({name})", fontsize=13)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2. object gallery: one row per class, curve + nodes + graph in one panel
# --------------------------------------------------------------------------- #
def objects(examples: dict[int, MultiCurve], path: Path) -> None:
    rows = [90, 16, 92, 42, 88]
    fig, axes = plt.subplots(len(rows), 2, figsize=(14.0, 2.5 * len(rows)),
                             gridspec_kw={"wspace": 0.10, "hspace": 0.42})
    for r, target in enumerate(rows):
        mc = examples[target]
        band = 2 if 2 in mc.bands else next(iter(mc.bands))
        t, y = mc.bands[band]
        qc = quantify(t, y)
        kinds = np.asarray(qc.kind)
        sig = np.isin(kinds, ("peak", "trough"))

        ax = axes[r, 0]
        ax.plot(qc.sample_t, qc.sample_y, "-o", ms=2.2, lw=0.7, color="#555555")
        ax.set_ylabel(f"{NAMES[target]}\nflux", fontsize=9)
        ax.set_title(f"detections ({qc.sample_t.size} points)", loc="left", fontsize=8.5)
        if r == len(rows) - 1:
            ax.set_xlabel("days since first detection", fontsize=8)

        ax = axes[r, 1]
        ax.plot(qc.sample_t, qc.sample_y, color="0.90", lw=0.7)
        for i, j in qc.edges:
            ax.plot([qc.t[i], qc.t[j]], [qc.y[i], qc.y[j]], color=BLUE, lw=0.45, alpha=0.30)
        ax.plot(qc.t[kinds == "peak"], qc.y[kinds == "peak"], "^", ms=6, color=PEAK, ls="none", zorder=4)
        ax.plot(qc.t[kinds == "trough"], qc.y[kinds == "trough"], "v", ms=6, color=TROUGH, ls="none", zorder=4)
        ax.plot(qc.t[sig], qc.y[sig], "o", ms=3.2, color=BLUE, zorder=3)
        other = ~sig
        if other.any():
            ax.plot(qc.t[other], qc.y[other], "o", ms=2.6, mfc="white", mec="#9a9a9a", mew=0.8,
                    ls="none", zorder=3)
        ax.set_title(f"event graph ({qc.n_nodes} nodes, {qc.n_edges} edges, band {BAND_NAMES[band]})",
                     loc="left", fontsize=8.5)
        if r == len(rows) - 1:
            ax.set_xlabel("days since first detection", fontsize=8)
        ax.tick_params(labelsize=7)

    handles = [
        Line2D([], [], marker="o", color="#555", lw=0, ms=3, label="detection"),
        Line2D([], [], marker="o", color=BLUE, lw=0, ms=4, label="event node"),
        Line2D([], [], marker="o", color="white", mec="#9a9a9a", lw=0, ms=3.4, label="endpoint/support"),
        Line2D([], [], marker="^", color=PEAK, lw=0, ms=5, label="peak"),
        Line2D([], [], marker="v", color=TROUGH, lw=0, ms=5, label="trough"),
        Line2D([], [], color=BLUE, lw=0.8, alpha=0.5, label="visibility edge"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    fig.suptitle("Five PLAsTiCC classes: what the graph keeps from each light curve", fontsize=13)
    fig.subplots_adjust(top=0.93, bottom=0.07, left=0.09, right=0.99)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. audit: deletion of the dominant event, and band removal, on one object
# --------------------------------------------------------------------------- #
def audit(mc: MultiCurve, path: Path) -> None:
    from quantification.features import summarize

    band = 2 if 2 in mc.bands else next(iter(mc.bands))
    t, y = mc.bands[band]
    qc = quantify(t, y)
    kinds = np.asarray(qc.kind)
    sig = np.where(np.isin(kinds, ("peak", "trough")))[0]
    proms = qc.prominence
    top = int(sig[np.argmax(proms[sig])]) if sig.size else None

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0), gridspec_kw={"wspace": 0.26})

    ax = axes[0]
    ax.plot(qc.sample_t, qc.sample_y, color="0.85", lw=0.8)
    ax.plot(qc.t[sig], qc.y[sig], "o", ms=4.5, color=BLUE)
    if top is not None:
        ax.plot(qc.t[top], qc.y[top], "o", ms=11, mfc="none", mec=PEAK, mew=2.0)
        half = 0.20 * (qc.t.max() - qc.t.min())
        ax.axvspan(qc.t[top] - half, qc.t[top] + half, color=PEAK, alpha=0.10, lw=0)
        ax.annotate("dominant event\n(deleted in the audit)", (qc.t[top], qc.y[top]),
                    textcoords="offset points", xytext=(14, 18), fontsize=8, color=PEAK,
                    arrowprops=dict(arrowstyle="-", color=PEAK, lw=0.8))
    ax.set_title("(a) locate the event", loc="left", fontsize=10)
    ax.set_xlabel("days since detection")

    ax = axes[1]
    keep = np.ones(qc.sample_t.size, dtype=bool)
    if top is not None:
        half = 0.20 * (qc.t.max() - qc.t.min())
        keep = np.abs(qc.sample_t - qc.t[top]) > half
    ax.plot(qc.sample_t[keep], qc.sample_y[keep], "-o", ms=2.6, lw=0.7, color="#555555")
    ax.plot(qc.sample_t[~keep], qc.sample_y[~keep], "x", ms=5, color=PEAK, ls="none")
    if sig.size and top is not None:
        surviving = sig[sig != top]
        ax.plot(qc.t[surviving], qc.y[surviving], "o", ms=3.5, color=BLUE)
    ax.set_title("(b) remaining evidence after deletion", loc="left", fontsize=10)
    ax.set_xlabel("days since detection")

    ax = axes[2]
    ax.axis("off")
    feats = summarize(qc)
    survived = summarize(quantify(qc.sample_t[keep], qc.sample_y[keep])) if keep.sum() >= 3 else {}
    keys = ["prominence_max", "n_signal_per_sample", "coherence", "flux_std"]
    rows = []
    for k in ("prominence_max", "n_signal_per_sample", "flux_std", "spacing_cv"):
        a = feats.get(k, float("nan"))
        b = survived.get(k, float("nan"))
        rows.append((k, a, b))
    ax.text(0.02, 0.95, "(c) features before / after the deletion", transform=ax.transAxes,
            fontsize=10, va="top")
    ax.text(0.02, 0.82, "feature", transform=ax.transAxes, fontsize=8.5, weight="bold")
    ax.text(0.58, 0.82, "before", transform=ax.transAxes, fontsize=8.5, weight="bold")
    ax.text(0.80, 0.82, "after", transform=ax.transAxes, fontsize=8.5, weight="bold")
    for i, (k, a, b) in enumerate(rows):
        y = 0.72 - i * 0.12
        ax.text(0.02, y, k, transform=ax.transAxes, fontsize=8)
        ax.text(0.58, y, f"{a:.3f}", transform=ax.transAxes, fontsize=8)
        ax.text(0.80, y, f"{b:.3f}", transform=ax.transAxes, fontsize=8,
                color=PEAK if abs(a - b) > 1e-6 else INK)

    fig.suptitle("Deletion audit on one light curve: the dominant event carries the summary", fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.14)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def node_selection(path: Path) -> None:
    """One dense TESS object under every selector at the same budget."""
    from quantification.selection import select

    import csv

    rows = list(csv.DictReader((ROOT / "data/raw/tess/manifest.csv").open()))
    # a dense RR Lyrae, folded for legibility
    cand = [r for r in rows if r["class"] == "RR Lyrae" and r.get("period")]
    row = max(cand, key=lambda r: int(r["n"]))
    data = np.loadtxt(ROOT / row["file"], delimiter=",", skiprows=1)
    t, y = data[:, 0], data[:, 1]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if t.size > 2000:
        idx = np.unique(np.round(np.linspace(0, t.size - 1, 2000)).astype(int))
        t, y = t[idx], y[idx]
    period = float(row["period"])
    phase = (t / period) % 1.0
    sort = np.argsort(phase)
    phase, y = phase[sort], y[sort]
    grid_t = phase * period
    keep = np.concatenate([[True], np.diff(grid_t) > 0])
    grid_t, y = grid_t[keep], y[keep]

    names = ["uniform", "degree", "turning", "hybrid"]
    fig, axes = plt.subplots(1, len(names), figsize=(15.5, 3.6), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, name in zip(axes, names):
        idx = select(grid_t, y, 60, name)
        ax.plot(grid_t, y, color="0.86", lw=0.8)
        for i in np.nonzero(np.isin(np.arange(grid_t.size), np.arange(1, grid_t.size)))[0][:0]:
            pass
        edges = []
        from quantification.quantify import visibility_edges
        sub_t, sub_y = grid_t[idx], y[idx]
        for i, j in visibility_edges(sub_t, sub_y):
            ax.plot([sub_t[i], sub_t[j]], [sub_y[i], sub_y[j]], color=BLUE, lw=0.35, alpha=0.25)
        ax.plot(sub_t, sub_y, "o", ms=2.8, color=PEAK if name != "uniform" else MUTED)
        ax.set_title(f"{name} ({idx.size} nodes)", fontsize=9.5)
        ax.set_xlabel("days within one period", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("normalized flux")
    fig.suptitle(f"Same budget, different nodes: {row['name']} ({row['gcvs_type']}), folded", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    style()
    lc, meta = load_training(
        ROOT / "data/raw/plasticc_train_lightcurves.csv.gz",
        ROOT / "data/raw/plasticc_train_metadata.csv.gz",
    )
    curves = curves_multiband(lc, meta, TARGETS, n_per_class=180, min_bands=3, min_points=3,
                              window=150.0, seed=0)
    by_class: dict[int, MultiCurve] = {}
    for target in TARGETS:
        label = TARGETS.index(target)
        # prefer a densely sampled object so the graph shows real structure
        picks = [c for c in curves if c.label == label]
        if picks:
            by_class[target] = max(
                picks,
                key=lambda c: sum(t.size for t, _ in c.bands.values()),
            )
        else:
            by_class[target] = example(lc, meta, target)

    out = ROOT / "results"
    pipeline(by_class[90], "SN Ia", out / "lynx_pipeline.png")
    objects(by_class, out / "lynx_objects.png")
    audit(by_class[16], out / "lynx_audit.png")
    node_selection(out / "lynx_nodes.png")
    print("wrote", ", ".join(str(p) for p in sorted(out.glob("lynx_*.png"))))


if __name__ == "__main__":
    main()
