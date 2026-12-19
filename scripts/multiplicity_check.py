#!/usr/bin/env python3
"""Sensitivity analysis: multiplicity across the reported budget comparisons.

The bootstraps report 95% percentile CIs. For this *sensitivity* check only, we
approximate each paired difference by a normal with sd = CI half-width / 1.96,
derive a two-sided p-value, and apply Holm-Bonferroni within each dataset across
the budgets tested. This is an approximation, not a replacement for the
pre-registered percentile-CI decision.

The pre-registered C1a confirmatory arm is budget 10 only, so corrections across
budgets apply to the secondary 20/40-node arms, not to the primary test.

Usage:  uv run python scripts/multiplicity_check.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCES = [
    ("results/lowbudget_claim.json", "TESS (C1a)", "turning", "uniform"),
    ("results/lowbudget_claim_synth.json", "dense synthetic (C1a)", "turning", "uniform"),
    ("results/lowbudget_claim_kepler.json", "Kepler GCVS (C1a)", "turning", "uniform"),
    ("results/lowbudget_claim_kepler_eb.json", "Kepler EB (C1a)", "turning", "uniform"),
    ("results/lowbudget_claim_eb_phase.json", "Kepler EB (C15)", "phase", "uniform"),
    ("results/lowbudget_claim_tess_phase.json", "TESS (C15)", "phase", "uniform"),
]


def approx_p(d: dict) -> float:
    mean = d["mean_difference"]
    half = (d["ci95"][1] - d["ci95"][0]) / 2.0
    if half <= 0:
        return 0.0 if mean != 0 else 1.0
    z = abs(mean) / (half / 1.96)
    return math.erfc(z / math.sqrt(2.0))


def holm(pairs: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    ordered = sorted(pairs, key=lambda x: x[1])
    m = len(ordered)
    out = []
    for i, (name, p) in enumerate(ordered):
        adj = min(1.0, (m - i) * p)
        out.append((name, p, adj))
    return sorted(out, key=lambda x: list(dict(pairs).keys()).index(x[0]))


def main() -> None:
    report: dict = {}
    print(f"{'dataset':26s} {'budget':>6s} {'diff':>7s} {'p':>9s} {'holm':>9s}  survives")
    for path, label, a, b in SOURCES:
        src = ROOT / path
        if not src.exists():
            continue
        d = json.loads(src.read_text())
        pairs = []
        diffs = {}
        budgets = d.get("budgets")
        if budgets is None:
            prefix = f"{a}_minus_{b}_"
            budgets = sorted(
                {int(k[len(prefix):]) for k in d["differences"]
                 if k.startswith(prefix) and k[len(prefix):].isdigit()}
            )
        for k in budgets:
            key = f"{a}_minus_{b}_{k}" if f"{a}_minus_{b}_{k}" in d["differences"] else str(k)
            entry = d["differences"][key]
            diffs[str(k)] = entry["mean_difference"]
            pairs.append((str(k), approx_p(entry)))
        adjusted = holm(pairs)
        report[label] = {
            k: {"difference": diffs[k], "p_approx": p, "p_holm": q, "survives": q < 0.05}
            for k, p, q in adjusted
        }
        for k, p, q in adjusted:
            print(f"{label:26s} {k:>6s} {diffs[k]:+7.3f} {p:9.2g} {q:9.2g}  "
                  f"{'yes' if q < 0.05 else 'no'}")
        print()
    out = ROOT / "results/multiplicity_check.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
