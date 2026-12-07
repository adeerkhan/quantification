# quantification

**Quantify light as sparse, timestamped event graphs — and audit the predictions.**

This repo turns a light curve into a turning-point visibility graph (the LYNX-ECG
idea, moved from heartbeats to light), then learns from that sparse representation.
Every node keeps its time and flux, so a prediction can be audited by deleting or
warping a physically meaningful region and scoring the curve again.

Status: **Stage 0 complete**, plus a **Stage 1 smoke test** on real PLAsTiCC light
curves. No graph neural network yet, on purpose: the point is to validate the
representation and the audit machinery before scaling anything up.

## Quick start

```bash
uv sync
uv run pytest
uv run python scripts/stage0_demo.py     # synthetic, ~5 s on CPU, seed 0
# after downloading the two PLAsTiCC files into data/raw/ (see Stage 1):
uv run python scripts/stage1_smoke.py    # real light curves, ~30 s on CPU
```

Outputs:

- `results/stage0_summary.png` — class examples, one visibility graph, transfer
  scores, deletion audit.
- `results/stage0_metrics.json` — every number reported below, plus feature names.

## Pipeline

1. **Quantify.** Robust flux normalization (median / 5–95% range), noise-aware
   turning-point detection (`scipy.signal.find_peaks`, prominence ≥ 2.5σ), support
   nodes across gaps longer than 6 median cadences, natural-visibility edges
   directed forward in time. Node = (time, flux); edge = (Δt, Δflux).
2. **Represent.** Either 26 interpretable event features (spacing, prominence
   structure, occupancy, autocorrelation, run structure) or a 64-bin resampling of
   the curve (the dense baseline).
3. **Learn.** Gradient-boosted trees (Stage 0 stand-in for the graph network).
4. **Audit.** Delete a waveform window, re-quantify the remaining samples, re-score.

## Stage 0: synthetic near/far cohorts

Four classes share one generation grammar: `periodic`, `eclipsing`, `transient`
(fast-rise, slow-decay), `irregular` (stochastic variability). The **far** cohort
imitates distant light: periods and event timescales stretched by a synthetic
redshift z ∈ [0.1, 0.4], amplitudes dimmed, noise increased, sampling thinned —
while the observing window stays the same. This is a designed stress test, not
real cosmology.

Seed 0: 420 train, 180 in-distribution (ID) test, 400 far test.

| Model | inputs / curve | ID macro F1 | far macro F1 |
| --- | --- | --- | --- |
| event features + GBDT | 26 summary features (10% of samples as events) | **0.994** | **0.736** |
| binned curve + GBDT | 64 bins + 2 scalars | 0.873 | 0.721 |
| chance | — | 0.250 | 0.250 |

Compression: 0.29 nodes per sample (0.10 signal events per sample, the rest are
support nodes), 4.36 edges per node, 1.5 ms per curve on CPU.

**Stability across seeds 0/1/2.** Event features: ID 0.994/0.983/0.972, far
0.736/0.860/0.839. Binned: ID 0.873/0.922/0.898, far 0.721/0.701/0.696. The event
representation wins the far cohort in all three seeds.

**Deletion audit (eclipsing, 45 test curves).** Delete every *primary* dip
(prominence ≥ 50% of the strongest dip), re-quantify, re-score. Targeted deletion
drops p(eclipsing) by **0.443**; deleting the same number of random events drops it
by **0.009**; targeted beats random on **91%** of curves. Across seeds 0/1/2 the
targeted drop is 0.443/0.472/0.407, random 0.009/0.040/0.058, win rate 91/87/82%.

Note the contrast with deleting only the single deepest dip: that does *nothing*
(win rate 44%). The evidence is redundant across cycles, so the audit has to remove
the region *type* — the same lesson as deleting the QRS complex in every beat.

### What this does and does not show

- Does show: the event representation is competitive with a dense baseline at a
  fraction of the samples, transfers better across a designed regime shift, and
  its decisions localize to the physically expected events.
- Does not show: anything about graph neural networks yet, or forecasting; the
  real-data check below is a smoke test, not a benchmark entry.
- Caveats: single synthetic grammar, hand-built features, gradient-boosted trees,
  small cohorts, and a shift we designed ourselves. Treat the numbers as a
  pipeline check, not a result about nature.

## Stage 1 smoke: real PLAsTiCC light curves

The public PLAsTiCC training set (7,848 objects; DOI
[10.5281/zenodo.2539456](https://doi.org/10.5281/zenodo.2539456)) is remarkably
sparse: after keeping real detections, the median object has **3 detected points
per passband**. That is exactly the regime the event representation was built for.
We keep one band per object (the best-sampled one, ≥ 8 points) and five classes
with enough support: SN Ia, AGN, RR Lyrae, SN II, microlensing.

1,000 objects (200/class), 70/30 split, seed 0:

| Model | macro F1 |
| --- | --- |
| event features | **0.759** |
| binned curve | 0.664 |
| chance | 0.200 |

Per class, events vs bins: SN Ia 0.85/0.72, AGN 0.56/0.60, RR Lyr 0.91/0.67,
SN II 0.66/0.70, microlensing 0.82/0.63. Across seeds 0/1/2: events
0.759/0.748/0.755, bins 0.664/0.662/0.707.

The event representation wins on real light, most clearly for periodic (RR Lyr)
and smooth (microlensing) classes, while AGN is hard for both — slow stochastic
variability from ~10 points carries little shape information.

Download the public files into `data/raw/` (`plasticc_train_lightcurves.csv.gz`,
`plasticc_train_metadata.csv.gz`), then run `uv run python scripts/stage1_smoke.py`.

Caveats: one band per object, hand features, 8–20 points per curve, no flux
uncertainties, no color or redshift. This is a smoke test, not a benchmark entry.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/quantification/synth.py` | synthetic near/far light-curve cohorts |
| `src/quantification/quantify.py` | turning points, support nodes, visibility graph |
| `src/quantification/features.py` | 26 event features and the 64-bin baseline |
| `src/quantification/models.py` | GBDT wrapper and metrics |
| `src/quantification/audit.py` | waveform-window deletion, event selection |
| `src/quantification/plasticc.py` | minimal PLAsTiCC reader (single best band) |
| `scripts/stage0_demo.py` | end-to-end synthetic experiment + figure |
| `scripts/stage1_smoke.py` | real PLAsTiCC smoke test |
| `tests/` | visibility correctness, turning points, support gaps, finiteness |

## Roadmap

**Stage 1 — real light curves (smoke test done).**
- PLAsTiCC unblinded training light curves: public, ~8k labeled objects, 21.6 MB
  compressed (DOI [10.5281/zenodo.2539456](https://doi.org/10.5281/zenodo.2539456)).
- Done: single-band event features vs binned curves, 5 classes, 1,000 objects.
- Next: pool all six passbands as channels (bands ↔ ECG leads), weight by
  `flux_err`, use the full 14-class target set, and add an early-time cut (first
  50% of each curve) to test forecasting-style prediction.
- TESS/Kepler variable stars via MAST (`lightkurve`): near regime, dense and clean,
  for the cross-survey transfer test in Stage 3.

**Stage 2 — graph network.**
Replace GBDT summaries with a hierarchical GNN mirroring LYNX: GINE within
segment → attention across segments → attention across bands → head. Target
~300k parameters. Compare accuracy, compute, storage, and sample efficiency.

**Stage 3 — audits at scale.**
Phase deletion (rise/plateau/decline), phase scrambling, period rescaling by
(1+z), exact band Shapley. Pre-register the interventions. Cross-survey transfer
(Kepler → TESS, ZTF → PLAsTiCC).

**Stage 4 — forecasting next turning points.**
Given the first half of a curve, predict the *events* that follow (time, amplitude,
kind) rather than resampled flux — early warning for transients, with the same
audit hooks.

## Hypotheses

- **H1 (skill at lower cost):** event graphs match or beat sample-level models at
  a fraction of the compute and storage.
- **H2 (transfer across regime):** rest-frame time and relative amplitude make a
  model trained on nearby, dense light transfer better to distant, sparse light.
- **H3 (audits are physically valid):** interventions change predictions in the
  direction physics predicts, above chance.

Stage 0 and the Stage 1 smoke test are first checks of H1 and H3, on synthetic
and real light curves. H2 is the open question.

## License and data

Code: MIT (add `LICENSE` before publishing). No data is stored in this repo;
every Stage 1 source is public and licensed by its provider.
