# quantification

**Quantify light as sparse, timestamped event graphs — and audit the predictions.**

This repo turns a light curve into a turning-point visibility graph (the LYNX-ECG
idea, moved from heartbeats to light), then learns from that sparse representation.
Every node keeps its time and flux, so a prediction can be audited by deleting or
warping a physically meaningful region and scoring the curve again.

Status: **the pre-registered low-budget claim holds on TESS and dense synthetic
curves, fails on both Kepler cohorts, and a phase-coverage analysis explains the
Kepler failure and repairs it.** The headline model is classical (event
features + gradient-boosted trees); the hierarchical GNN, event-token
transformer and JEPA pretraining were all built and all lost to the feature
model at this data scale (recorded as negative results). `PAPER.md` is the
write-up, `CLAIMS.md` the claim ledger, `MILESTONE.md` the decision view.

## Headline results

| Question | Result |
| --- | --- |
| Event features vs dense baseline | 0.759 vs 0.664 (PLAsTiCC single band); 0.802 vs 0.396 (TESS, full length) |
| Six-band PLAsTiCC | **0.802** macro F1 (colour features + dropout) vs chance 0.20 |
| Sparsity at matched node budget | turning wins on dense light (0.628 vs 0.402 at 10 nodes, TESS) and fails on sparse PLAsTiCC |
| Attribution vs necessity | Spearman ρ = +0.14: band Shapley does not rank what retraining needs |
| Hierarchical GNN | loses on sparse PLAsTiCC (0.649 vs 0.756), ties at best on dense TESS |
| Cross-survey TESS → Kepler | 0.478 zero-shot vs chance 0.25; pooling surveys hurts |

Every number is reproduced by a script in `scripts/` and stored in `results/`.
`MILESTONE.md` is the decision view; the rest of this file is the full record.
The paper draft is [`PAPER.md`](PAPER.md) — it centres the pre-registered C1a
test, reports the three-dataset replication and the negative results, and keeps
`CLAIMS.md` as its appendix.

## Quick start

```bash
uv sync
uv run pytest
uv run python scripts/stage0_demo.py       # synthetic, ~5 s on CPU, seed 0
# after downloading the two PLAsTiCC files into data/raw/ (see Stage 1):
uv run python scripts/stage1_smoke.py      # single-band real light curves
uv run python scripts/stage2_multiband.py  # six bands as channels + Shapley
uv run python scripts/gate_budget.py       # matched-budget sparsity head-to-head
uv run python scripts/gate_dense.py        # the same gate where compression is possible
uv run python scripts/fetch_tess.py        # TESS light curves of GCVS variable stars
uv run python scripts/fetch_kepler_eb.py 200  # Kepler EB morphology cohort (power test)
uv run python scripts/gate_tess.py         # the gate on dense real light
uv run python scripts/audit_necessity.py   # band Shapley vs retrain-without-band
uv run python scripts/train_gnn.py        # hierarchical GNN vs the feature model
uv run python scripts/make_figures.py      # result figures
uv run python scripts/lynx_figures.py      # LYNX-style representation figures
```

Outputs:

- `results/stage0_summary.png` — class examples, one visibility graph, transfer
  scores, deletion audit.
- `results/stage0_metrics.json` — every number reported below, plus feature names.
- `results/stage2_multiband.json`, `results/stage2_arrays.npz` — band results and
  per-object Shapley values.
- `results/budget_headtohead.json`, `results/dense_gate.json`,
  `results/tess_gate.json` — the gate.
- `results/color_ablation.json`, `results/necessity.json` — colour ablation, audit.
- `results/gnn.json`, `results/gnn_attention.npz` — GNN runs and band attention.
- `results/fig_bands.png`, `fig_pipeline.png`, `fig_performance.png`,
  `fig_attribution.png`, `fig_budget.png`, `fig_necessity.png`, `fig_color.png`,
  `fig_tess.png`, `fig_gnn.png`.

## Pipeline

![pipeline](results/lynx_pipeline.png)

*The LYNX-style view of one real PLAsTiCC object: (a) the detections of one
passband, (b) the turning points and support nodes that survive, (c) the natural
visibility graph those nodes form, (d) the six passbands as channels feeding the
per-band graph encoder, the band tokens, cross-band attention and the head. The
full class gallery is in `results/lynx_objects.png` and a deletion audit of one
curve in `results/lynx_audit.png`.*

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
| all six bands (clean) | **0.761** |
| all six bands (band dropout; used for Shapley) | **0.802** |
| u band alone (n=93) | 0.62 |
| g band alone (n=201) | 0.53 |
| r band alone (n=263) | 0.52 |
| i band alone (n=263) | 0.50 |
| z band alone (n=242) | 0.48 |
| Y band alone (n=176) | 0.44 |
| chance | 0.200 |

The per-band classifier sees only one band's normalized block, so it cannot
recover colour. Adding cross-band colour (all 15 pairwise log median-flux
ratios, brightness-independent) and per-band detection counts lifts the
dropout model from 0.737 to 0.802 and is consistent across seeds: paired
ablation 0.732→0.802, 0.672→0.746, 0.696→0.720 (mean **+0.056**). Band dropout
masks a band's colour pairs along with its block, so Shapley still attributes
exactly what each band contributes. Colour is the single largest feature win so
far and it costs nothing at inference.

No single passband comes close to the six-band model. The confusion matrix is
dominated by SN Ia ↔ RR Lyrae (0.15), AGN → SN II (0.22) and RR Lyrae →
microlensing (0.11) — the remaining errors are physically adjacent classes, not
well-sampled ones.

Exact Shapley over bands (mean contribution to the true-class probability,
band-dropout model): SN Ia r +0.14 / i +0.13; RR Lyrae u +0.19 / g +0.12; SN II
i +0.20 / z +0.14; AGN z +0.17 / r +0.17; microlensing Y +0.31 / r +0.19. The
important bands differ by class, so the band axis carries real information
rather than acting as a decorative channel.

Caveats: PLAsTiCC detections include catastrophic outliers. Robust clipping
(chord-consistency against neighbours, MAD + `flux_err` thresholds) and
inverse-variance peak weighting are implemented in `multiband.clean_points` but
are **off by default**: an ablation showed no macro-F1 gain (seed 0:
0.737 → 0.707 cleaned, 0.709 weighted peak; seed 1: 0.673 → 0.650 / 0.657). The
features are already robust because normalization is percentile-based and
turning points are prominence-thresholded. The window width is a single choice,
and RR Lyrae are under-sampled at PLAsTiCC's cadence (their sub-day pulsations
alias; the classifier uses amplitude/colour structure, not a resolved pulse).
The illustrative figures show full light curves for context; the model reads the
150-day windows.

Figures (all in `results/`):

| Figure | What it shows |
| --- | --- |
| `fig_bands.png` | six-passband grid with turning points, three classes |
| `fig_pipeline.png` | light curve → turning points → visibility graph → model |
| `fig_performance.png` | single-band vs multi-band skill, confusion matrix |
| `fig_attribution.png` | mean band Shapley heatmap + per-object examples |

Caveats: hand features + gradient-boosted trees, curated example objects for the
figures, no GNN yet.

## Stage 2, all PLAsTiCC classes

The same pipeline on every target (names only where certain, the rest numeric):

| model | macro F1 |
| --- | --- |
| clean, 13 classes | **0.473** |
| band dropout | 0.404 |
| chance | 0.077 |

1,643 objects; target 64 had no usable windowed curves and was dropped. The representation extends to every class at ~6× chance, but the 5-class numbers do not carry over: with 13 overlapping classes and strong imbalance the macro F1 halves. RR Lyrae (0.77), SN II (0.71) and microlensing (0.68) stay strong, TDE reaches 0.62, while rare or confusable classes collapse (target 53: 0.00 on 21 objects, target 6: 0.08, target 67: 0.13, target 52: 0.14). Band dropout *hurts* at this class count (0.404 vs 0.473) because removing bands at random dilutes the few examples of rare classes. The five-class result remains the headline for comparability.

## Gate: matched-budget head-to-head

The sparsity claim needs a fair fight: at the *same number of retained points per
band*, which points should the graph keep? Three selectors under one cap (the
budget is a maximum; a band with fewer points keeps all of them, so all 900
objects participate at every budget and the budget axis is not confounded with
object difficulty):

- **turning** — endpoints plus the most prominent extrema,
- **uniform** — evenly spaced detections,
- **degree** — the highest natural-visibility degree (what an all-point HVG
  keeps when forced to a budget).

Same 900 objects, 3 seeds (0/1/2), 70/30 split, event features + GBDT, clean
training. Mean ± s.d. macro F1 across seeds; mean nodes actually used per band in
parentheses:

| budget | uniform | degree | turning |
| --- | --- | --- | --- |
| 4 | 0.565 ± 0.010 (3.8) | 0.581 ± 0.007 (3.8) | **0.584 ± 0.029** (3.2) |
| 5 | **0.631 ± 0.008** (4.5) | 0.581 ± 0.012 (4.5) | 0.572 ± 0.046 (3.3) |
| 6 | **0.642 ± 0.025** (5.1) | 0.611 ± 0.030 (5.1) | 0.584 ± 0.043 (3.3) |
| 8 | **0.662 ± 0.038** (6.1) | 0.659 ± 0.004 (6.1) | 0.577 ± 0.036 (3.4) |
| 10 | **0.670 ± 0.025** (6.7) | 0.656 ± 0.025 (6.7) | 0.578 ± 0.032 (3.4) |

References with no cap: event features on all points **0.696**; all-point HVG
degree descriptors 0.478; chance 0.200.

**Reading.** At budget 4 — the only budget where the cap binds for all three —
they are within noise (turning 0.584 with 3.2 nodes, degree 0.581, uniform 0.565
with 3.8). Turning-point selection then saturates: these PLAsTiCC bands are so
sparse that there are only ~3.3 extrema per band on average, so turning cannot
spend a larger budget while uniform keeps improving (0.565 at 3.8 nodes to 0.670
at 6.7). At ~3.3 nodes turning recovers ~0.58 of the 0.696 available with all
points: a useful low-budget summary, but not the same skill at a fraction of the
nodes.

Two limits on what this shows. The HVG degree reference (0.478) is far below the
event features on the same all-point data (0.696), so the value is in the event
summary, not in HVG degree statistics. And PLAsTiCC's median band has 6 points,
so "all points" is only ~2× the turning set: this dataset can barely test
compression at all. The sparsity claim gets its real test on dense light curves
(TESS/Kepler), not here.

**Gate verdict on PLAsTiCC: fail as stated.** No GNN is built on that evidence
alone; the project moves to audits and early-time forecasting, and the sparsity
claim is re-tested on dense curves.

### Regime check: dense synthetic curves

PLAsTiCC cannot test compression (6 points per band), so the same gate runs on
synthetic curves with 300–700 samples each (4 classes, 720 objects, 3 seeds,
70/30 split, event features + GBDT). References: event features on all points
**0.991**, 64-bin dense baseline 0.899, chance 0.25.

| budget | uniform | degree | turning |
| --- | --- | --- | --- |
| 10 | 0.729 ± 0.024 (10) | 0.794 ± 0.024 (10) | **0.880 ± 0.023** (10) |
| 20 | 0.911 ± 0.008 (20) | 0.883 ± 0.017 (20) | **0.933 ± 0.022** (20) |
| 40 | **0.982 ± 0.006** (40) | 0.962 ± 0.011 (40) | 0.980 ± 0.012 (36) |
| 80 | **0.994 ± 0.002** (80) | 0.972 ± 0.013 (80) | 0.974 ± 0.012 (49) |
| 160 | 0.992 ± 0.002 (160) | **0.991 ± 0.007** (160) | 0.975 ± 0.008 (49) |

**Reading.** When there is something to compress, turning points are the best
selector at small budgets: at 10 nodes they reach 0.880 against 0.729 for uniform
sampling, and already match the 64-bin dense baseline (0.899) with 10 event
nodes. At 36–49 nodes they are within ~0.01 of the all-point ceiling, which
uniform sampling reaches only at 80–160 nodes. Past ~49 nodes turning saturates
(no more extrema) while uniform keeps adding anti-aliasing information, which is
why uniform eventually edges ahead. So the sparsity claim is regime-dependent:
it holds on dense curves at the low-budget end, and it cannot be tested on
PLAsTiCC at all.

### Dense real light: TESS

The same gate on real dense light. Light curves come from TESS at 120 s cadence
for GCVS-labeled variable stars, with labels taken from the GCVS catalog via
HEASARC TAP (Simbad/Vizier are unreachable from this environment). Curves are
decimated to 2,000 points; cross-validation folds are grouped by star so no
star leaks between train and test. 112 curves from 51 stars in five classes
(Cepheid, Delta Scuti, eclipsing, Mira, RR Lyrae), second sectors included where
available. A random forest replaces the GBDT recipe, which collapses to a
constant prediction at this sample size.

| budget | uniform | degree | turning |
| --- | --- | --- | --- |
| 10 | 0.402 ± 0.073 (10) | 0.395 ± 0.079 (10) | **0.628 ± 0.101** (10) |
| 20 | 0.500 ± 0.090 (20) | 0.623 ± 0.073 (20) | **0.661 ± 0.116** (19.6) |
| 40 | 0.618 ± 0.101 (40) | 0.609 ± 0.116 (40) | **0.729 ± 0.097** (37.6) |
| 80 | **0.749 ± 0.115** (80) | 0.699 ± 0.089 (80) | 0.742 ± 0.124 (66.2) |
| 160 | 0.775 ± 0.079 (160) | 0.691 ± 0.086 (160) | **0.800 ± 0.113** (97.4) |

References: event features on all 2,000 points **0.857 ± 0.098**; 64-bin
baseline 0.482 ± 0.076; chance 0.20.

**Reading.** On real dense light, turning points are the best selector at every
cap except a hairline loss at 80 nodes: at 10 nodes (0.5% of the samples) they
reach 0.628 against 0.402 for uniform sampling, and they lead at 160 (0.800 vs
0.775). The gap is largest where it matters, at small budgets. The event
representation also crushes the binned baseline on these gappy,
systematics-heavy curves (0.857 vs 0.482 at full length). The ordering matches
the dense synthetic check; the absolute level is lower here because the real set
is harder.

Caveats: 51 stars in five broad GCVS classes, one to two sectors per star, ±0.1
fold-to-fold spread from the sample size, and a random forest as the classifier.
It is a real-light confirmation, not a benchmark entry.

## Band-necessity audit: Shapley is not necessity

Is the Stage 2 band attribution actually telling us which passbands matter?
Shapley explains one trained model's predictions. Necessity asks a different
question: if a passband were missing from the data entirely, how much skill would
be lost? Same 900 objects, same split, colour model (baseline macro F1 0.802):

| band | mean \|Shapley\| | F1 drop, mask at inference | F1 drop, retrain without band |
| --- | --- | --- | --- |
| u | 0.057 | +0.040 | +0.036 |
| g | 0.090 | +0.058 | +0.039 |
| r | **0.209** | +0.066 | **+0.084** |
| i | 0.195 | +0.060 | +0.035 |
| z | 0.183 | +0.068 | **+0.018** |
| Y | 0.139 | +0.054 | +0.040 |

Rank agreement between Shapley and retrain-necessity: Spearman **ρ = +0.14**
(p = 0.79) — no significant agreement, and before the colour features the same
audit gave ρ = −0.26. The clearest mismatch is stable: `z` ranks third by Shapley
but last by necessity. The model leans on `z` when it is present (inference drop
+0.068), yet retraining recovers almost all of it (drop +0.018): reliance is
substitutable, and colour gives the other bands enough information to replace it.
`r` is both the most attributed and the most necessary band.

Caveats: all retrain drops are small (≤ 0.084, comparable to the ±0.03 seed
noise), so no single band is necessary; and a Spearman correlation over six bands
has little power. What survives is the qualitative point, and it matters for the
"auditable" claim: **band Shapley describes what the model uses, not what the
data needs, and the two rankings do not agree.** Audit claims should be phrased
accordingly.

## Hierarchical GNN: built, and the honest result

The gate on dense real light cleared, so the graph network was built:
GINE message passing inside each passband graph (3 layers, 64 hidden), one token
per band (mean-pooled nodes + band embedding + optionally the 26 event features),
masked multi-head attention across the bands an object actually has, then an MLP
head. 73k parameters for the graph-only model, 75k with event features. Training
uses the same 900 objects and split as Stage 2, band dropout 0.2, early stopping
on a 15% slice of train, three seeds (~6 s per seed on CPU).

| model | macro F1 (3 seeds) |
| --- | --- |
| GNN, graph only | 0.604 ± 0.023 |
| GNN + event features (hybrid) | 0.649 ± 0.008 |
| colour GBDT (feature model) | **0.756** (0.802 at seed 0) |
| all-point HVG descriptors | 0.478 |

**Reading.** The GNN works, is tested, and does not beat the feature model
anywhere. PLAsTiCC: hybrid 0.649 ± 0.008 vs 0.756. Dense synthetic: 0.964 vs
0.975. Dense TESS, on exactly the same 109 curves and four classes: 0.768 vs
0.806 at 40 nodes, 0.839 vs 0.834 at 160, and 0.913 vs 0.909 on the full graph —
ties at best. An earlier apparent TESS win disappeared once the feature
reference was recomputed on the GNN's own class set (the five-class reference is
harder). The GNN is a working architecture without a demonstrated advantage; the
feature model stays the default, and the GNN's data hunger on PLAsTiCC is the
only clear verdict.

Transfer was tested and does not work: pretraining the GNN on TESS full graphs
and fine-tuning on PLAsTiCC gives 0.632 ± 0.028 vs 0.639 ± 0.017 from scratch
(identical fine-tuning recipe, 3 seeds). Dense-light graph features do not carry
to sparse multi-band transients, so the data-hunger of the sparse regime is not
fixed by pretraining elsewhere.

## Early-time classification

How fast does the evidence accumulate? Truncate each 150-day window at
25/50/75/100% of its span, rebuild features (colour and counts included) from
the prefix, and score the same dropout model, 3 seeds:

| fraction | points/object | bands/object | macro F1 |
| --- | --- | --- | --- |
| 25% | 6.0 | 1.7 | 0.396 ± 0.031 |
| 50% | 14.4 | 2.9 | 0.519 ± 0.024 |
| 75% | 22.2 | 3.5 | 0.577 ± 0.030 |
| 100% | 35.5 | 4.5 | **0.756 ± 0.034** |

Skill accumulates roughly steadily; there is no early plateau. At the halfway
cut (near the brightest point) we already hold ~69% of the final skill, and the
largest single jump is the last quarter, the post-peak decline, where
supernova types separate. Caveat: the cut is a fraction of the peak-centered
window, so this measures "predict the rest given up to the peak", not blind
early detection.

## Forecasting the next turning point

The "next heartbeat" capability. Per band, cut the window at 0 d (brightest
point) or −25 d, describe the prefix (26 event features + last event's time,
amplitude, prominence, kind, spacing), and predict the next turning point after
the last observed sample: time gap, amplitude change, kind. Grouped 70/30 split
by object, 3 seeds. Baselines are the trivial ones.

| cut | dt MAE model | median interval | persistence | dy MAE model | no change | kind acc model | majority | flip last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 d | **5.05 d** | 12.29 | 16.23 | **0.808** | 0.874 | 0.899 | 0.793 | **0.904** |
| −25 d | **4.88 d** | 10.83 | 25.60 | **1.209** | 1.319 | **0.835** | 0.674 | 0.807 |

**Reading.** Timing is the real win: the model halves the error of the best
trivial interval baseline. Amplitude is a marginal gain. The kind of the next
event is the honest failure: at the peak cut, simply alternating peak/trough
beats the model (0.904 vs 0.899); only with the earlier cut does the model beat
alternation (0.835 vs 0.807). So the next event is predictable in *when*, not
reliably in *what*.

Caveats: 427/384 band samples from 183/147 objects, per-band on sparse
PLAsTiCC; a dense corpus would give more suffix events per curve.

**Dense TESS repeat.** On TESS sectors (cuts at 30–70% of the span, folds
grouped by star, 104 samples per cut from 51 stars) the profile inverts:
predicting the *kind* is trivial (0.99–1.00, exactly matching "flip last", because
extrema alternate), while timing is no better than the median interval.

| cut | dt MAE model | median interval | kind acc model | flip last |
| --- | --- | --- | --- | --- |
| 30% | 0.42 d | 0.40 | 0.991 | 0.991 |
| 50% | 1.17 d | 1.09 | 1.000 | 1.000 |
| 70% | 0.37 d | 0.33 | 0.990 | 0.990 |

So next-event prediction pays off where events are irregular (PLAsTiCC
transients: timing halves the baseline error) and has nothing to add where they
are quasi-regular (TESS pulsators: the median interval is already optimal and
alternation determines the kind). That is a useful boundary for the method, not
a failure of the implementation.

## Intervention audit: what the model relies on

The colour dropout model is trained once (0.802), then the test curves are
altered in physically meaningful ways and re-scored with no retraining:

| intervention | macro F1 | Δ | mean true-class p |
| --- | --- | --- | --- |
| clean | 0.802 | — | 0.746 |
| time reversal | 0.722 | −0.080 | 0.675 |
| timescale × 0.5 | 0.802 | **0.000** | 0.747 |
| timescale × 2 | 0.802 | **0.000** | 0.747 |
| rest frame, 1/(1+z) | 0.802 | **0.000** | 0.746 |
| flux shuffled across times | 0.576 | −0.226 | 0.563 |

**Reading.** The event summary is exactly invariant to time dilation: every time
feature is relative to the curve's span, so halving, doubling or de-redshifting
the times changes no prediction at all. That helps H2 (robustness to distance)
but means duration carries no weight, which costs discriminative power. Time
reversal costs 0.08, so the model does use rise/decay asymmetry. Shuffling flux
costs 0.23 but still leaves 0.58, far above chance: part of the skill is the
ordered event structure and part is marginal/colour statistics that survive
shuffling.

## Cross-survey transfer: TESS → Kepler

A second real survey, same label source. 138 Kepler long-cadence curves were
downloaded from MAST for GCVS stars in the Kepler field (HEASARC TAP), 83 of
them in our five classes (no Cepheids were observed in the field sample).
Features are the single-channel event summary of each curve.

| setting | macro F1 |
| --- | --- |
| TESS in-survey (grouped CV) | 0.845 |
| Kepler in-survey (grouped CV) | 0.879 |
| TESS → Kepler, zero-shot | **0.478** (chance 0.25) |
| TESS + Kepler pooled → Kepler | 0.828 |

**Reading.** The representation transfers across instruments, cadences and
bandpasses about 2× above chance without any adaptation, which is a real H2
signal. But pooling the surveys *hurts* the Kepler score (0.828 vs 0.879): the
TESS feature distribution pulls the model away from Kepler's, so naive mixing is
worse than using the target survey alone.

Per-survey z-scoring (unsupervised, no labels; in-survey scores are unchanged
because trees are invariant to monotone transforms) does not fix it cleanly:
pooling improves to 0.868 (still below Kepler-only 0.879) while zero-shot
transfer *drops* from 0.478 to 0.325. The cross-survey shift is not a simple
location/scale shift, so real domain adaptation (not standardization) is what
the transfer result calls for. The practical rule stands: use the target
survey's own data; mixing surveys needs explicit adaptation.

## Data

No data is stored in this repository; `data/raw/` is gitignored.

| Dataset | Source | How to get it |
| --- | --- | --- |
| PLAsTiCC training light curves + metadata | Zenodo, DOI [10.5281/zenodo.2539456](https://doi.org/10.5281/zenodo.2539456) | download the two `plasticc_train_*.csv.gz` files into `data/raw/` |
| TESS light curves (GCVS-labeled variables) | MAST, labels via HEASARC TAP | `uv run python scripts/fetch_tess.py` |
| Kepler light curves (GCVS-labeled variables) | MAST, labels via HEASARC TAP | `uv run python scripts/fetch_kepler.py` |

## Figures

All figures are generated by `uv run python scripts/make_figures.py` and saved in `results/`.

| Figure | What it shows |
| --- | --- |
| ![lynx_pipeline](results/lynx_pipeline.png) | LYNX-style schematic: detections → turning points → visibility graph → band channels |
| ![lynx_objects](results/lynx_objects.png) | one densely sampled object per class: what the graph keeps |
| ![lynx_audit](results/lynx_audit.png) | deletion audit of the dominant event on one curve |
| ![lynx_nodes](results/lynx_nodes.png) | one folded RR Lyrae under all four selectors at the same 60-node budget |
| ![budget](results/fig_budget.png) | matched-budget gate: dense synthetic (left) vs sparse PLAsTiCC (right) |
| ![tess](results/fig_tess.png) | TESS gate at 112 curves, GNN overlay, folded RR Lyrae with turning vs uniform nodes |
| ![color](results/fig_color.png) | colour-feature ablation and class-mean colour heatmap |
| ![performance](results/fig_performance.png) | single-band vs multi-band skill and confusion matrix |
| ![attribution](results/fig_attribution.png) | exact band Shapley heatmap and per-object examples |
| ![necessity](results/fig_necessity.png) | band Shapley vs retrain-without-band necessity |
| ![gnn](results/fig_gnn.png) | GNN training, band attention per class, model comparison |
| ![early](results/fig_early.png) | early-time classification vs fraction of the window |
| ![forecast](results/fig_forecast.png) | next turning-point forecast, sparse vs dense light |
| ![audit](results/fig_audit.png) | intervention audit (reversal, time dilation, shuffling) |
| ![14class](results/fig_14class.png) | 13-class PLAsTiCC confusion matrix and per-class F1 |
| ![transfer](results/fig_transfer.png) | cross-survey transfer TESS → Kepler |
| ![earth](results/fig_earth.png) | Earth-light: content recovery and example scattered light |
| ![patchiness](results/fig_patchiness.png) | Earth-light temporal content (surface patchiness) vs node budget |
| ![earth_gnn](results/fig_earth_gnn.png) | full-density Earth-light: GNN on GPU vs hand features |
| ![earth_period](results/fig_earth_period.png) | rotation-period recovery from scattered light |
| ![period_baselines](results/fig_period_baselines.png) | period recovery vs the Lomb–Scargle baseline at 0.5% and 2% noise |
| ![period_real](results/fig_period_real.png) | real TESS: recovered vs catalogued period, harmonics visible |
| ![period_improved](results/fig_period_improved.png) | harmonic/alias-aware selection vs the periodogram peak, per class |
| ![period_posterior](results/fig_period_posterior.png) | probabilistic selection and its calibration check (fails) |
| ![period_generative](results/fig_period_generative.png) | harmonic-model evidence vs the other selectors, and its calibration |
| ![scalegraph](results/fig_scalegraph.png) | multi-scale persistence graph: extrema across smoothing scales, with survival |
| ![invariance](results/fig_invariance.png) | invariance gate: deviation under time dilation, flux scaling, decimation |
| ![repr_ladder](results/fig_repr_ladder.png) | TESS representation ladder: summaries vs transformer vs multi-scale |
| ![lowbudget](results/fig_lowbudget.png) | low-budget claim: star-level bootstrap means with 95% CI and paired differences |
| ![claim_replication](results/fig_claim_replication.png) | C1a across four datasets: paired turning−uniform differences with 95% CI on TESS, dense synthetic and two Kepler cohorts |
| ![eb_phase_diagnosis](results/fig_eb_phase_diagnosis.png) | EB null mechanism: extrema plateau while phase-spread improves, and dip-phase coverage |
| ![phase_generalization](results/fig_phase_generalization.png) | Phase repair across real surveys: large on Kepler EBs, neutral on TESS |
| ![phase_periods](results/fig_phase_periods.png) | Phase selector under four period conditions: coherent folds win, shuffled loses |
| ![period_clouds](results/fig_period_clouds.png) | period recovery with and without changing clouds |
| ![bands](results/fig_bands.png) | six-passband grid with detected turning points |

## Earth-light: content from scattered light

The project's north-star thought experiment in miniature: an observer sees the
disk-integrated light of a rotating planet and has to recover *what it contains*.
The toy model (`src/quantification/earthshine.py`) puts 150 ocean / land /
vegetation / cloud patches on a sphere, each with a six-band spectrum
(vegetation has the red edge, ocean is blue, clouds are grey), and integrates
the visible hemisphere as the planet spins. Five planet classes, 120 curves each,
720 steps over 15 rotations.

Result: all-point macro F1 **1.000**, and the event graph at a 10-node budget
still reaches **0.98–1.00** (chance 0.20). The honest reading is that mean
content is carried by the disk-averaged colours, so this task does not stress
sparsity at all — but it does show the pipeline recovers "what the light
contains" from very few nodes.

**Temporal content.** The harder version keeps the same mixture and mean colour
and changes only the *spatial arrangement* of the surface (well-mixed vs
clustered), so the rotation modulation is the only clue. Recovery: all-point
**0.906** (chance 0.33); at 10 nodes uniform 0.788, degree 0.772, turning
**0.626**. Turning points are the *worst* small-budget selector here, because
the modulation lives between the extrema, not at them; they only catch up at 40
nodes (0.880 vs 0.875). What content you want decides which nodes are right:
event-shaped classes favour turning points, modulation-shaped content favours
even coverage.

A 50/50 hybrid (half the budget to turning points, half to an even fill) was the
obvious hedge and it fails: split budgets dilute both halves. On TESS at 10
nodes it reaches 0.511 against 0.628 for turning alone; on this patchiness task
0.717 against 0.788 for uniform. It wins nowhere and loses clearly at small
budgets. A selector has to commit to a content type or allocate nodes
adaptively; halving is not hedging.

**Full density, GPU.** The simulator supplies unlimited data, so the same two
tasks were run at full 6 × 720-point graphs with a 3-layer GNN on CUDA
(300 curves/class, 80 epochs, 3 seeds) against the event features on the same
curves:

| task | event features (RF) | GNN (GPU) | chance |
| --- | --- | --- | --- |
| planet content (5 classes) | **1.000** | 0.998 | 0.20 |
| surface patchiness (3 levels) | **0.915** | 0.804 | 0.33 |

Content is saturated for both. On the temporal task the hand features win by
0.11 even with a GPU and unlimited data: the autocorrelation and spacing
features summarise the rotation modulation more directly than message passing
over 700-node graphs does. More compute does not rescue the GNN when the right
summary is already in the feature set.

**Rotation period.** The hardest "what does the light contain" target: recover
how fast the planet spins from the light alone. 1,500 curves, log-uniform periods
0.5–10 d, 20 days of observation, six 960-point band graphs, GNN on CUDA,
100 epochs, 3 seeds. Target is log period; error is reported in days.

| model | period MAE | relative error | R² (log period) |
| --- | --- | --- | --- |
| GNN (GPU) | **0.21 d** | 0.06 | **0.991** |
| event features | 0.23 d | 0.06 | 0.985 |
| predict the median | 2.13 d | 0.94 | 0.000 |

The spin period is essentially read off the light: a 6% relative error across an
order of magnitude of rotation rates, and the GNN edges the hand features. This
is the strongest positive result for the project's central premise — scattered
light, treated as a time series, carries the physical state of the body that
emitted it.

**Against the field's baseline.** The literature treats the period as readily
measurable and benchmarks learned estimators against the Lomb–Scargle periodogram,
with 2% photometric noise as a realistic level (S2, S3, S4). Re-running with that
baseline and noise level changes the verdict:

| noise | GNN | event features | Lomb–Scargle |
| --- | --- | --- | --- |
| 0.5% | 0.21 d (R² 0.991) | 0.23 d (R² 0.985) | **0.15 d** (R² 0.959) |
| 2% | 0.46 d (R² 0.943) | 0.51 d (R² 0.928) | **0.17 d** (R² 0.956) |

Lomb–Scargle wins on absolute error at both noise levels and degrades far less
with noise (0.15 → 0.17 d versus 0.21 → 0.46 d). The GNN's only advantage is a
higher log-period R² at low noise, i.e. fewer gross relative errors, but that
does not survive realistic noise. So the honest statement is: scattered light
does carry the spin, but a 40-year-old periodogram extracts it better than either
learned model — and any learned period estimator has to beat Lomb–Scargle to
count.

**Real data exposes worse.** The same periodogram on the 103 TESS curves with a
catalogued GCVS period recovers only **54% within 5%**; another 22% land on a
harmonic. Cepheids, δ Scuti and RR Lyrae recover well (median relative error
0.01–0.02), but eclipsing binaries are systematically off by a factor (median
0.50, the half-period ambiguity), short-period δ Scuti alias badly, and
400-day Miras are unrecoverable in a 27-day sector. The simulated 0.991 R² was
measuring a clean world.

**Fixing the two structured failures.** Two corrections follow directly from
that error structure: a wider frequency search (down to 0.005 d, so δ Scuti
periods are inside the grid), and a half-period promotion that compares folded
profiles — promote the peak to 2P only when folding at the peak shows one
minimum but folding at 2P shows exactly two minima of unequal depth (an
eclipse's primary and secondary), plus a daily-alias check. On the same 103
curves:

| selector | within 5% (all) | within 5% (recoverable) | fixed / broken |
| --- | --- | --- | --- |
| periodogram peak | 0.57 | 0.59 | — |
| harmonic + alias | **0.65** | **0.67** | 12 / 4 |

Eclipsing half-period cases are repaired (TZ Men 4.29 → 8.57 d, EW Cha 1.91 →
3.82 d, Y Hyi 1.78 → 3.54 d), δ Scuti aliasing drops to a 0.00 median error,
and Cepheids keep their own period (median 0.03) — an earlier, looser rule had
promoted 11 Cepheids to 2P/3P and lost more than it gained. Four Cepheid
regressions remain, and eclipsing binaries with a shallow secondary are still
missed: the depth threshold that protects pulsators is the same knob that hides
those eclipses. Miras stay unrecoverable because their periods exceed the
baseline, which no post-processing can fix.

**A probabilistic selector was built and failed.** Replacing the hard rule with
a posterior over the candidate family (Gaussian BIC on the folded-curve residual
with a log-uniform prior, tempered for model misspecification) is the obvious
next step, and the calibration check rejects it:

| selector | within 5% (all) | within 5% (recoverable) | top-2 coverage |
| --- | --- | --- | --- |
| periodogram peak | 0.57 | 0.59 | — |
| posterior argmax | 0.51 | 0.53 | 0.62 |
| physical rule (PDM + depth) | **0.65** | **0.67** | — |

And the confidence is inverted: 100 of 103 curves claim ≥ 95% confidence, and
those are right 53% of the time; the two curves at 50–80% confidence are wrong
100% of the time. The failure is not a tuning issue — the binned-profile
likelihood is misspecified, so the numbers it produces are not probabilities.
`period_posterior` stays in the code with that warning in its docstring; the
point estimate comes from `select`. A usable posterior needs a proper generative
model (a Gaussian process or an explicit harmonic model with a noise term), not
a residual BIC.

**So the generative model was built too, and it helps only a little.** A
truncated Fourier series per candidate, with the coefficients integrated out
(Gaussian prior, Gaussian noise), gives a marginal evidence that penalises
complexity properly instead of through bin counts:

| selector | within 5% | stated confidence |
| --- | --- | --- |
| periodogram peak | 0.57 | — |
| residual-BIC posterior | 0.51 | all ≥ 95% |
| harmonic-model evidence | 0.59 | all ≥ 95% |
| physical rule (PDM + depth) | **0.65** | — |

Two principled reasons it cannot do better, both measured rather than assumed.
The Fourier basis at `P` contains `2/P` as a higher harmonic, so the evidence
can never prefer `2P` over `P` for a signal that is periodic at `P` — harmonic
ambiguity is unidentifiable in this basis, and the physical unequal-minima rule
still has to make that call. And the probabilities remain overconfident (103 of
103 curves at ≥ 95%), because the noise level is estimated from first
differences and the model is still approximate. The generative machinery is kept
as a research instrument with both limits in its docstring; `select` remains the
production estimate.

**Changing clouds reverse the ranking.** Time-variable cloud cover is the
documented hard case (Teinturier et al. 2022). Adding daily cloud
re-randomization (30% of patches per day) at 2% noise:

| method | period MAE | relative error | R² |
| --- | --- | --- | --- |
| GNN (GPU) | **0.74 d** | 0.20 | **0.892** |
| event features | 0.76 d | 0.22 | 0.885 |
| Lomb–Scargle | 1.87 d | 1.28 | −0.03 |

Lomb–Scargle collapses to no skill (R² −0.03) because clouds break the
stationarity it assumes, while the learned models keep most of theirs. This is
the first setting in the project where a learned representation clearly beats the
classical baseline — and it is a warning that "our model is worse than
Lomb–Scargle" and "our model is better than Lomb–Scargle" are both true,
depending on whether the nuisance variability is stationary.

## A graph built for light curves: multi-scale persistence

The single-scale turning-point graph cannot say whether an extremum is noise
that dies at the next smoothing level or a feature that survives five. The
multi-scale persistence graph (`src/quantification/scalegraph.py`) puts nodes at
turning points detected at 0, 1, 2, 4, 8 and 16 day smoothing scales, connects
them by natural visibility *within* a scale and by persistence links to the same
event at the next scale, and gives every node a survival count (how many further
scales its chain reaches). It is a layered graph a network can walk in time and
in scale.

![scalegraph](results/fig_scalegraph.png)

The honest evaluation: as *tabular summaries* it does not beat the single-scale
event features.

| dataset | single-scale events | multi-scale graph | both |
| --- | --- | --- | --- |
| dense TESS, 4 classes | **0.903** | 0.751 | 0.897 |
| PLAsTiCC, 5 classes | **0.718** | 0.429 | 0.729 |

On dense light the per-scale summaries are strictly worse, and on sparse
multi-band light they add +0.011, inside the ±0.03 seed noise. Two reasons the
summaries underperform even though the graph carries real structure: the
smoothing scales are absolute while light-curve timescales differ by orders of
magnitude between classes, and a handful of per-scale numbers cannot express the
layered topology — which is why the next test for this representation is message
passing *on the graph*, not feature extraction from it. Two bugs were found and
fixed along the way: scales are now FWHM-based, and persistence is a chain length
rather than a per-link count; sparse bands no longer produce NaN features.

## Invariance gate (a standing requirement)

Before any accuracy number, a representation must describe the object rather
than the observation. `src/quantification/invariance.py` runs physical
symmetries on real curves — time dilation ×2 and ×0.37, a 137-day time shift,
flux ×1000+50 and ×0.001, decimating every second point, duplicating each point
— and reports the worst relative deviation per transform.

![invariance](results/fig_invariance.png)

| representation | units (time and flux) | decimation |
| --- | --- | --- |
| event features (26) | pass (≤ 1e-9) | **fail 0.511** (tol 0.25) |
| multi-scale graph (23) | **fail 0.5 and 1.7** | **fail 0.766** |
| dense bins (66) | pass | pass 0.137 |

Two findings, one retroactive. The multi-scale graph smooths at **absolute day
scales**, so dilating time changes its features by 0.5–1.7 — its poor transfer
was a units bug, now catchable before a training run. The event features are
unit-invariant but **not sampling-invariant**: decimating the curve moves them
by 0.51, because event detection itself depends on cadence. The dense 66-bin
baseline passes everything, a reminder that the simplest representation is the
most symmetric.

## Light as a sequence of events: the event-token transformer

`src/quantification/eventtransformer.py` turns each turning point into a token
(kind, relative amplitude, prominence, width, log gap to the previous event) and
reads the sequence with attention biased by **log time separation in median-gap
units**. Mean pooling makes the output permutation-invariant, and because times
are in gap units the model is time-dilation invariant by construction — the gate
passes it by design rather than by luck.

On the same 109 TESS curves, four classes and grouped folds:

| reading | macro F1 |
| --- | --- |
| single-scale event features | **0.903** |
| event-token transformer (GPU, 3 seeds) | 0.814 ± 0.090 |
| multi-scale graph features | 0.751 |

The transformer is competitive and invariant, but at 109 curves it loses to the
summaries by 0.09. That is now the third independent instance of the same
pattern — the estimator needs more data than the tabular summary — and it is why
the next scale-up is data, not architecture.

## Does JEPA pretraining help?

A minimal Joint-Embedding Predictive Architecture was tested on event tokens:
mask a contiguous block of an unlabeled event sequence, let an online encoder
read the context and a small predictor output the latent embeddings of the
masked positions, and match them to an EMA target encoder (stop-gradient,
smooth-L1 in latent space). Pretraining used 2,500 unlabeled sequences
(PLAsTiCC passbands + TESS + Kepler); fine-tuning used the same 109 labelled
TESS curves and folds as the supervised transformer.

| model | macro F1 |
| --- | --- |
| single-scale event features | **0.903** |
| event transformer, supervised | 0.814 |
| JEPA-pretrained transformer | 0.737 ± 0.128 |
| multi-scale graph features | 0.751 |

The pretraining loss fell from 0.003 to 0.000 by epoch 5 without the embeddings
collapsing (per-dimension std 0.40 versus 0.37 at random init), which means the
masked-event prediction task was simply too easy: short event sequences make
the EMA target too predictable, so the objective did not force transferable
features, and fine-tuning came out worse. This is the fourth estimator to lose
to the summaries at this data scale, and it matches the JEPA caveat: the method
is built for large corpora and typically needs anti-collapse regularisation.
The code is kept as a tested module; the conclusion is that JEPA does not help
at 109 labelled curves and 2,500 short sequences.

## Statistical check of the low-budget claim

The TESS gate point estimates (turning 0.628 vs uniform 0.402 at 10 nodes) were
a single split. The claim was pre-registered and tested with 100 star-level
cluster-bootstrap replicates (resample stars with replacement, 3-fold grouped CV
inside each replicate, paired differences on identical folds; see `CLAIMS.md`).
After expanding the catalogue to 111 stars (211 curves) the same protocol gives:

| budget | turning − uniform | 95% CI | win rate |
| --- | --- | --- | --- |
| 10 | **+0.156** | **[+0.009, +0.299]** | 98% |
| 20 | +0.121 | [−0.022, +0.261] | 94% |
| 40 | +0.096 | [−0.013, +0.222] | 96% |
| full curve | 0.931 | — | — |

(Earlier runs: 50 stars +0.187 [−0.013, +0.335]; 82 stars +0.164
[−0.00005, +0.309].)

**Replication on dense synthetic curves.** The same protocol on 800 dense
synthetic curves (4 classes, 300–700 points each, bootstrap over curves):

| budget | turning − uniform | 95% CI | win rate |
| --- | --- | --- | --- |
| 10 | **+0.083** | **[+0.055, +0.110]** | 100% |
| 20 | +0.016 | [−0.006, +0.031] | 94% |
| full curve | 0.995 | — | — |

The 10-node effect replicates with a much tighter interval (smaller only
because the full-curve ceiling is 0.995); budget 20 again does not clear zero,
confirming that the supportable claim is at 10 nodes, not 20.

**Kepler quarters: direction holds, replication does not reach significance.**
The same bootstrap on 83 Kepler long-cadence quarter curves from 42 stars
(Delta Sct, Eclipsing, Mira, RR Lyrae) gives +0.056 at budget 10 with a 95% CI
of [−0.155, +0.257] and a 74% win rate; budget 20 is +0.092 [−0.122, +0.310],
budget 40 −0.003. The effect is positive but the interval is wide: 42 stars is
underpowered, and the Kepler sample is Mira-heavy (slow variables with a 90-day
baseline that gives few events to select). So C1a is supported on TESS and
synthetic, **not replicated on Kepler at current size** — a failure to replicate
by power, recorded as such in the ledger rather than dropped.

**Kepler eclipsing binaries: a well-powered non-replication.** The wider GCVS
field yielded only one star with Kepler data out of 508 catalog targets, so the
power move used the Kepler Eclipsing Binary Catalog instead: 1,050 long-cadence
curves from 524 systems in three morphology classes (detached, semi-detached,
overcontact), fetched by `scripts/fetch_kepler_eb.py`. The *same* bootstrap gives:

| budget | turning − uniform | 95% CI | win rate |
| --- | --- | --- | --- |
| 10 | +0.056 | [−0.015, +0.120] | 94% |
| 20 | −0.029 | [−0.097, +0.027] | 18% |
| 40 | −0.090 | [−0.134, −0.028] | 0% |
| full curve | 0.812 | — | — |

This is not an underpowered null: with 524 stars the 10-node interval is tight
and still includes zero, and uniform sampling wins decisively at 20 and 40
nodes. C1a therefore **does not generalize to this Kepler task**.

**Why it fails, and the repair (C15).** The condition means show a plateau, not
noise: turning points go 0.546 → 0.575 → 0.607 at 10/20/40 nodes while uniform
goes 0.490 → 0.604 → 0.698. A diagnostic (`scripts/eb_null_diagnosis.py`, 30
replicates) found that turning points keep 40% of their nodes in dips but only
across **1.65 distinct orbital phases** — they spend the budget on the deepest
eclipses and miss the secondary eclipse and out-of-eclipse modulation that
separate the morphology classes. A new selector, **phase-spread extrema** (one
most-deviant point per equal orbital-phase bin, using the catalog period), keeps
the same dip fraction across 3.94 phases. In the diagnostic it reaches 0.655 at
10 nodes and 0.755 at 40.

Because this hypothesis was generated from the EB null itself, it was recorded
in `CLAIMS.md` as post-hoc before a fresh 100-replicate confirmatory bootstrap
on the same cohort (`scripts/lowbudget_claim_eb_phase.py`):

| budget | phase − uniform | 95% CI | win rate | phase − turning |
| --- | --- | --- | --- | --- |
| 10 | **+0.171** | **[+0.110, +0.241]** | 100% | +0.115 [+0.052, +0.171] |
| 20 | +0.122 | [+0.074, +0.178] | 100% | +0.151 [+0.092, +0.218] |
| 40 | +0.060 | [+0.020, +0.090] | 100% | +0.150 [+0.110, +0.200] |

Phase means are 0.661 / 0.727 / 0.758 at 10/20/40 nodes against a full-curve
0.812, so the repair recovers nearly all of the available skill with 20–40
nodes. This is an in-cohort confirmation of a post-hoc hypothesis, not an
independent replication; the boundary is **orbital-phase coverage**, not sparsity
itself.

**Independent TESS check: neutral, not a general win.** The same phase selector
on real TESS light (`scripts/lowbudget_claim_tess_phase.py`, 100 replicates, 105
stars with usable GCVS periods) gives phase−uniform **+0.138 [−0.023, +0.263]**
at 10 nodes and **+0.118 [−0.036, +0.239]** at 20, with phase−turning only
+0.016 [−0.092, +0.158] and +0.006 [−0.125, +0.134]. Phase is effectively tied
with plain turning on TESS; both are ahead of uniform, but this period-available
subset (198 curves, 105 stars) has a CI that crosses zero, unlike the full TESS
cohort used for C1a. So the repair helps where prominence ranking clusters dips
(Kepler EBs) and is neutral where it does not (TESS) — it is not a universal
improvement over plain turning points.

**Cross-survey coverage measurement.** `scripts/phase_coverage_surveys.py`
measures phase coverage directly on both surveys: turning points concentrate
their dips into **1.58** phase bins on TESS and **1.65** on Kepler EBs, while
the phase selector recovers 2.74 and 3.94 respectively. The dip clustering is
therefore universal, yet plain turning wins on TESS and loses on EBs: coverage
explains the EB *repair*, but the cross-survey *difference* is about what each
task's label needs from the phases. TESS variable-star class rides on period,
amplitude shape and asymmetry (already captured by turning points), while EB
morphology rides on the eclipse phases that prominence ranking collapses.

**Period-shuffle control: the gain is real alignment, not spreading.**
`scripts/phase_period_control.py` runs the same bootstrap at 10 nodes with each
star's period borrowed from another star: true periods 0.655, shuffled periods
**0.415**, uniform 0.494. Shuffled phase bins are *worse* than uniform, so the
repair works because the extrema land in the right orbital phases, not merely
because points are spread out.

**Budget sweep: the advantage is largest at the smallest budgets.** A sweep
from 5 to 40 nodes (`scripts/phase_budget_sweep.py`, 30 replicates) shows the
phase selector ahead of uniform at every budget, with the gap widest where
compression matters most:

| nodes | 5 | 8 | 10 | 15 | 20 | 40 | full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phase | 0.573 | 0.653 | 0.655 | 0.695 | 0.725 | 0.755 | 0.808 |
| uniform | 0.376 | 0.437 | 0.490 | 0.550 | 0.599 | 0.696 | — |
| gap | +0.197 | +0.216 | +0.165 | +0.145 | +0.126 | +0.059 | — |

Eight phase-spread nodes already match ten, and five nodes recover ~70% of the
full-curve score; every phase/uniform interval pair is separated.

**Deployability without catalogs.** `scripts/phase_estimated_period.py` replaces
the catalog period with the project's alias-aware estimate from the light curve
itself: **0.661** [0.622, 0.711] vs 0.655 for catalog periods and 0.490 for
uniform. Only 16% of estimates match the catalog within 5% (or a harmonic), so
the selector does not need the *correct* orbital period — a fold coherent with
the light is enough, while an incoherent (shuffled) one is worse than uniform.
The repair transfers to unlabeled curves; the mechanism is coherent folding,
not catalog knowledge.

![EB null mechanism and repair](results/fig_eb_phase_diagnosis.png)

**Verdict: the 10-node turning-point claim is supported on TESS and dense
synthetic, not replicated on either Kepler task; the ≤20-node claim fails;
phase-spread extrema repair the EB case.** At 10 nodes turning points beat
uniform by 0.156 on TESS and 0.083 on synthetic, both with CIs excluding zero;
on Kepler the effect is small (0.056 on both cohorts) and neither CI excludes
zero, but spreading extrema over the orbit wins by 0.171 on the well-powered EB
cohort. The ledger keeps the original wording and every arm rather than quietly
narrowing the claim after the fact.

## Robustness checks on the headline claims

Three checks were added after the main results, all reproducible from `scripts/`:

**Physical invariance of the phase selector.** The project treats invariance as
a gate before accuracy counts (C12). The new phase selector is checked with the
period transformed alongside the data: time dilation ×2, compression ×0.37,
shift +137 d and two affine amplitude changes all select the *identical* ten
indices across 200 EB curves; decimation and point repetition preserve phase
coverage exactly (`results/phase_invariance.json`). The repair is measuring the
light, not the cadence or units.

**Multiplicity sensitivity.** The bootstraps report percentile CIs; for a
sensitivity check only, each difference is approximated as normal and Holm's
correction is applied across the budgets within each dataset
(`scripts/multiplicity_check.py`, `results/multiplicity_check.json`). The
synthetic 10-node effect survives comfortably (adjusted p ≈ 9e-9) and every C15
EB budget survives (≤ 8e-4). **TESS's budget-10 effect does not survive if the
three budgets are treated as one family**: nominal p ≈ 0.035 becomes 0.11.
The pre-registered confirmatory arm was budget 10 only, so this is a caveat
about the exploratory budget sweep, not a failure of the registered test — but
it is reported rather than hidden.

**Nonparametric star-level check.** A leave-one-star-out test (`scripts/star_sign_test.py`)
trains on all other stars and scores each held-out star's curves at 10 nodes.
Turning wins on **50 stars**, loses on 21, ties on 40; sign p = 0.0008,
Wilcoxon p = 0.0066, mean per-star accuracy 0.732 vs 0.584. The TESS advantage
therefore holds across individual stars, not just within aggregate CV folds —
which is the sense in which the pre-registered budget-10 test was specified.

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
| `src/quantification/selection.py` | matched-budget node selection, HVG descriptors |
| `src/quantification/gnn.py` | hierarchical graph network (GINE + band attention) |
| `scripts/stage0_demo.py` | end-to-end synthetic experiment + figure |
| `scripts/stage1_smoke.py` | real PLAsTiCC smoke test |
| `scripts/stage2_multiband.py` | six-band classifier, per-band skill, Shapley |
| `scripts/gate_budget.py` | matched-budget sparsity head-to-head |
| `scripts/gate_dense.py` | the gate on dense synthetic curves |
| `scripts/fetch_tess.py` | TESS light curves of GCVS variable stars |
| `scripts/gate_tess.py` | the gate on dense real TESS light |
| `scripts/ablate_color.py` | paired colour-feature ablation |
| `scripts/audit_necessity.py` | band Shapley vs retrain-without-band |
| `scripts/train_gnn.py` | hierarchical GNN vs the feature model |
| `scripts/fetch_kepler.py`, `scripts/fetch_kepler_eb.py` | Kepler GCVS quarters and the balanced EB morphology cohort |
| `scripts/lowbudget_claim.py`, `_synth.py`, `_kepler.py` | pre-registered C1a bootstrap on TESS, synthetic and Kepler |
| `scripts/lowbudget_claim_eb_phase.py`, `_tess_phase.py` | phase-selector confirmation on EBs and independent TESS check |
| `scripts/eb_null_diagnosis.py` | EB plateau, per-class F1, importances, dip-phase coverage |
| `scripts/phase_coverage_surveys.py`, `phase_period_control.py` | cross-survey coverage and the period-shuffle control |
| `scripts/phase_invariance.py`, `multiplicity_check.py`, `star_sign_test.py` | period-aware invariance gate, Holm sensitivity, star-level sign test |
| `scripts/make_figures.py` | LYNX-style figure set |
| `tests/` | visibility correctness, turning points, support gaps, Shapley, selection, invariance, phase selection |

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
- Gate: the matched-budget head-to-head **failed** on PLAsTiCC but **passed on
  dense synthetic and dense real (TESS) curves at low budgets**, so the
  hierarchical GNN (GINE within a band graph → attention across segments →
  attention across bands → head) is now the next step rather than deferred.

**Stage 3 — audits at scale.**
- Done: band Shapley vs retrain-without-band necessity, which do not agree
  (ρ = +0.14, n = 6; the pre-colour model gave ρ = −0.26).
- Next: phase deletion (rise/plateau/decline), phase scrambling, period rescaling
  by (1+z), band Shapley on the GNN's attention. Pre-register the interventions.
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
synthetic and real light curves. The matched-budget gate found no H1 advantage on
PLAsTiCC at equal node counts, and the necessity audit showed band attribution
does not rank what the model needs (an H3 caveat). H2 is the open question.

## License and data

Code: [MIT](LICENSE). No data is stored in this repo; every source is public and
licensed by its provider (PLAsTiCC via Zenodo, TESS and Kepler via MAST).
