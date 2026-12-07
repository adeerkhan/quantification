# quantification

**Quantify light as sparse, timestamped event graphs — and audit the predictions.**

This repo turns a light curve into a turning-point visibility graph (the LYNX-ECG
idea, moved from heartbeats to light), then learns from that sparse representation.
Every node keeps its time and flux, so a prediction can be audited by deleting or
warping a physically meaningful region and scoring the curve again.

Status: **Stage 0 + Stage 1 + Stage 2 (multi-band)** complete. The current model
is classical (event features + gradient-boosted trees); the graph network and
forecasting are next. The Stage 2 sampling was corrected after a baseline-length
confound (see below).

## Quick start

```bash
uv sync
uv run pytest
uv run python scripts/stage0_demo.py       # synthetic, ~5 s on CPU, seed 0
# after downloading the two PLAsTiCC files into data/raw/ (see Stage 1):
uv run python scripts/stage1_smoke.py      # single-band real light curves
uv run python scripts/stage2_multiband.py  # six bands as channels + Shapley
uv run python scripts/make_figures.py      # LYNX-style figure set
```

Outputs:

- `results/stage0_summary.png` — class examples, one visibility graph, transfer
  scores, deletion audit.
- `results/stage0_metrics.json` — every number reported below, plus feature names.
- `results/stage2_multiband.json`, `results/stage2_arrays.npz` — band results and
  per-object Shapley values.
- `results/fig_bands.png`, `fig_pipeline.png`, `fig_performance.png`,
  `fig_attribution.png` — the visual set.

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

## Stage 2: six passbands as channels

Each object keeps one curve per passband — the direct analogue of ECG leads.
Features are computed per band and concatenated with a missing-band mask; the
classifier is trained with band dropout so it can score any available subset.

**A confound found and fixed.** The first version of this experiment required
≥5 detections in ≥4 bands. That silently selected long, host-dominated baselines:
SN Ia and microlensing objects had median spans of 884 and 916 days, versus 91
and 116 days for SN II and AGN. The classifier could separate classes by baseline
length, not light-curve shape, and its 0.896 macro F1 was inflated. Those numbers
are superseded.

The corrected experiment uses a **fixed 150-day window around the brightest
smoothed detection** (available at inference; no oracle peak) and requires ≥3
bands with ≥3 points inside it. Every class is now compared on the same temporal
evidence.

900 objects (180/class), 4.5 bands/object, 5 classes, 70/30 split, seed 0:

| Model | macro F1 |
| --- | --- |
| all six bands (clean) | **0.752** |
| all six bands (band dropout; used for Shapley) | 0.737 |
| u band alone (n=93) | 0.62 |
| g band alone (n=201) | 0.53 |
| r band alone (n=263) | 0.52 |
| i band alone (n=263) | 0.50 |
| z band alone (n=242) | 0.48 |
| Y band alone (n=176) | 0.44 |
| chance | 0.200 |

No single passband comes close to the six-band model. The confusion matrix is
dominated by SN Ia ↔ RR Lyrae (0.15), AGN → SN II (0.22) and RR Lyrae →
microlensing (0.11) — the remaining errors are physically adjacent classes, not
well-sampled ones.

Exact Shapley over bands (mean contribution to the true-class probability,
band-dropout model): SN Ia g +0.06 / r +0.09 / i +0.08; RR Lyrae u +0.19 /
g +0.09; SN II i +0.23 / z +0.18; AGN Y +0.17 / r +0.15; microlensing Y +0.29 /
r +0.15. The important bands differ by class, so the band axis carries real
information rather than acting as a decorative channel.

Caveats: PLAsTiCC detections include catastrophic outliers; no robust clipping
yet, and some individual predictions lean on bad points. There is no `flux_err`
weighting, the window width is a single choice, and RR Lyrae are under-sampled at
PLAsTiCC's cadence (their sub-day pulsations alias; the classifier uses
amplitude/colour structure, not a resolved pulse). The illustrative figures show
full light curves for context; the model reads the 150-day windows.

Figures (all in `results/`):

| Figure | What it shows |
| --- | --- |
| `fig_bands.png` | six-passband grid with turning points, three classes |
| `fig_pipeline.png` | light curve → turning points → visibility graph → model |
| `fig_performance.png` | single-band vs multi-band skill, confusion matrix |
| `fig_attribution.png` | mean band Shapley heatmap + per-object examples |

Caveats: hand features + gradient-boosted trees, curated example objects for the
figures, no GNN yet.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/quantification/synth.py` | synthetic near/far light-curve cohorts |
| `src/quantification/quantify.py` | turning points, support nodes, visibility graph |
| `src/quantification/features.py` | 26 event features and the 64-bin baseline |
| `src/quantification/models.py` | GBDT wrapper and metrics |
| `src/quantification/audit.py` | waveform-window deletion, event selection |
| `src/quantification/plasticc.py` | minimal PLAsTiCC reader (single best band) |
| `src/quantification/multiband.py` | per-band curves, band features, band dropout, Shapley |
| `scripts/stage0_demo.py` | end-to-end synthetic experiment + figure |
| `scripts/stage1_smoke.py` | real PLAsTiCC smoke test |
| `scripts/stage2_multiband.py` | six-band classifier, per-band skill, Shapley |
| `scripts/make_figures.py` | LYNX-style figure set |
| `tests/` | visibility correctness, turning points, support gaps, Shapley |

## Roadmap

**Stage 1 — real light curves (smoke test done).**
- PLAsTiCC unblinded training light curves: public, ~8k labeled objects, 21.6 MB
  compressed (DOI [10.5281/zenodo.2539456](https://doi.org/10.5281/zenodo.2539456)).
- Done: single-band event features vs binned curves, 5 classes, 1,000 objects;
  six-band channels with band Shapley (Stage 2 below).
- Next: use the full 14-class target set, weight by `flux_err`, add the early-time
  cut (first 50% of each curve), and repeat on TESS/Kepler variable stars via MAST
  (`lightkurve`) for the cross-survey transfer test.

**Stage 2 — multi-band model (done at feature level).**
- Done: six passbands as channels, band dropout, per-band skill, exact band
  Shapley.
- Next: replace the GBDT summary with a hierarchical GNN mirroring LYNX — GINE
  within a band graph → attention across segments → attention across bands →
  head. Target ~300k parameters. Compare accuracy, compute, storage, sample
  efficiency.

**Stage 3 — audits at scale.**
Phase deletion (rise/plateau/decline), phase scrambling, period rescaling by
(1+z), band Shapley on the GNN's attention. Pre-register the interventions.
Cross-survey transfer (Kepler → TESS, ZTF → PLAsTiCC).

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

Stage 0, the Stage 1 smoke test, and Stage 2 are first checks of H1 and H3, on
synthetic and real light curves. H2 is the open question.

## License and data

Code: MIT (add `LICENSE` before publishing). No data is stored in this repo;
every Stage 1 source is public and licensed by its provider.
