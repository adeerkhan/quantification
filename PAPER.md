# Sparse turning points beat uniform sampling when they cover the phases: a pre-registered four-cohort test and a Kepler repair

**Draft, 2026-12-16.** Code, data provenance, results and the full claim ledger are
public at <https://github.com/adeerkhan/quantification>. This is a working draft:
every number below is reproduced by a script in `scripts/` and stored in
`results/`; the complete audit trail, including claims that failed, is in
`CLAIMS.md`.

## Abstract

A light curve can be compressed to its turning points and represented as a
timestamped visibility graph, following the LYNX-ECG idea for heartbeats. Whether
those points are the *right* points to keep has not been tested at a matched node
budget on dense astronomical light. We pre-registered a claim in a public claim
ledger: at ten retained events per curve, turning-point selection beats uniform
sampling at the same budget. The protocol fixes the selector, the features, the
classifier, the folds and a two-sided 95% confidence-interval falsifier; only the
dataset changes. The claim is supported on 111 TESS stars (paired difference
**+0.156** macro F1, 95% CI **[+0.009, +0.299]**, win rate 98%) and on 800 dense
synthetic curves (**+0.083**, CI **[+0.055, +0.110]**, win rate 100%). It is *not
replicated* on either Kepler cohort: 42 GCVS-labelled stars give +0.056 with a
wide CI [−0.155, +0.257], and a well-powered cohort of 524 eclipsing-binary
systems gives +0.056 with a tight CI **[−0.015, +0.120]** that still includes
zero, while uniform sampling wins at 20 and 40 nodes. The originally stated
≤20-node claim fails on its 20-node arm everywhere and reverses on Kepler, so
we report the narrower result rather than moving the goalpost. A diagnostic shows
why the EB selector fails: prominence-ranked extrema keep 40% of their nodes in
eclipses but spread them over only 1.65 orbital phases. A post-hoc repair —
one most-deviant point per equal orbital-phase bin — wins by **+0.171**
[**+0.110, +0.241**] over uniform at 10 nodes on the same cohort (100% win rate),
recovering nearly all full-curve skill by 20–40 nodes. Because the repair was
generated from the null, we report it as an in-cohort confirmation; an
independent TESS check finds it neutral against ordinary turning points, so it is
a repair for a specific failure mode rather than a universal gain. A companion set of negative results — GNNs, an
event-token transformer, JEPA pretraining, multi-scale persistence features,
band-Shapley necessity and learned period estimation — bounds what the
representation does and does not buy.

## 1. Introduction

Visibility graphs map a time series to a graph whose nodes are samples and whose
edges encode mutual visibility [S4]. On light curves they have been used mainly
through all-point descriptors: average degree, clustering, transitivity, and
learned GNN variants [S1, S5, S7, S8]. The closest prior art extracts
HVG/DHVG/W-HVG descriptors from all points and reports competitive transient
classification with tree learners, explicitly without a bespoke deep architecture
[S5]. Turning-point-only graphs combined with GNNs were developed for ECG, where
they reached 0.889 macro F1 with roughly 14% of the storage of all-sample graphs
[S6]. No study we found compares node-selection strategies at *matched node
budgets* on light curves; that gap is the subject of this paper. Our search was a
field review of OpenAlex and arXiv on 2026-12-09, not a systematic review, so we
claim only that the comparison is absent from the indexes searched.

The question is practical. If most of the class information lives at extrema, a
telescope pipeline can transmit or store a handful of events instead of thousands
of cadences. If it lives in the sampling between extrema, the compression is
lossy and the honest answer is negative. These possibilities make different
predictions at the same budget, so the experiment is a fair head-to-head rather
than a comparison against a weaker baseline.

Two things this paper does **not** claim: that sparsity helps in all regimes
(PLAsTiCC bands have a median of six points and cannot test compression), and that
a graph neural network helps at this data scale (it does not; Section 4).

## 2. Methods

### 2.1 Representation

Flux is normalized by the median and the 5–95% range. Turning points are detected
with `scipy.signal.find_peaks` at prominence ≥ 2.5σ on both the series and its
negation, so quiet and bright extrema are treated symmetrically. Curves with gaps
longer than six median cadences additionally keep support nodes at the gap edges.
Edges are natural-visibility edges directed forward in time; a node is `(t, f)`
and an edge is `(Δt, Δf)`. Endpoints are always retained. This produces a sparse,
timestamped event graph — see the LYNX-style pipeline in Figure 1.

![One object from detection to event graph](results/lynx_pipeline.png)

*Figure 1. One real object: detections, surviving turning points and support
nodes, the resulting forward-in-time visibility graph, and the multi-band encoder
that consumes it. Full object gallery: `results/lynx_objects.png`.*

### 2.2 Features and classifier

Each curve is summarized by 26 interpretable event features: event spacing,
prominence structure, occupancy, autocorrelation and run structure, together with
robust flux statistics. The dense baseline is a 64-bin resampling of the same
curve. The headline classifier is gradient-boosted trees; for the small TESS and
Kepler bootstrap samples a random forest replaces it because the GBDT recipe
collapses to a constant prediction at that sample size. The multi-band model adds
six passbands as channels, per-band dropout and 15 cross-band colour ratios;
colour is a separate, paired-ablation result (Section 3.2).

### 2.3 Matched-budget protocol

Three selectors operate under one cap: **turning** (endpoints plus the most
prominent extrema), **uniform** (evenly spaced detections), and **degree** (the
highest all-point visibility degree). The budget is a maximum: a band with fewer
points keeps all of them, so every object participates at every budget and the
budget axis is not confounded with object difficulty. A fourth selector,
**phase-spread extrema**, was added later in response to the Kepler null: it
takes the most deviant point in each of k equal orbital-phase bins, using the
catalog period, so extrema keep their character but are forced to cover the
orbit. It is analysed as a post-hoc repair, not as part of the pre-registered
comparison.

### 2.4 Pre-registered claim, falsifier and bootstrap

The claim and its falsifier were written into the public `CLAIMS.md` ledger
before the confirmatory bootstrap was run (this is pre-registration in a project
ledger, not in an external registry). The protocol was then held fixed across
three dataset expansions:

> **C1a.** At 10 events per curve (about 0.5% of the samples of a dense curve),
> turning-point selection beats uniform sampling at the same budget.
> **Falsifier.** The two-sided 95% confidence interval of the paired
> turning-minus-uniform difference contains zero at budget 10.

Each replicate resamples whole stars with replacement (curves for the synthetic
cohort, which has no star structure), then runs stratified/grouped three-fold
cross-validation inside the resample. Turning and uniform are scored on identical
folds, and the *paired* difference is bootstrap-intervaled. Grouping by star
prevents a star leaking between train and test. We report 100 replicates; the
10-node arm is the confirmatory test and the 20- and 40-node arms are reported
without being promoted to claims after seeing the result.

### 2.5 Datasets

- **TESS.** 2-minute cadence light curves of GCVS-labelled variable stars from
  MAST (labels via HEASARC TAP; Simbad/Vizier were unreachable). The confirmatory
  corpus is 214 curves from 112 stars; 211 curves from 111 stars carry a usable
  label. Five classes: Cepheid, Delta Scuti, eclipsing, Mira, RR Lyrae. Curves are
  decimated to 2,000 points, and the fixed 150-day window around the brightest
  smoothed detection is used to remove baseline-length confounds.
- **Dense synthetic.** Four classes (periodic, eclipsing, transient, irregular)
  from a shared generation grammar, 200 curves per class, 300–700 samples each,
  exact labels. Bootstrap is over curves. The full-curve ceiling is high (0.995),
  so the effect size there is bounded by headroom.
- **Kepler GCVS quarters.** Long-cadence quarter curves from GCVS variables, 83
  curves from 42 stars in four classes (Delta Scuti, eclipsing, Mira, RR Lyrae).
  This is a second real survey with a different instrument, bandpass and ~90-day
  baseline, but the sample is Mira-heavy and small. A wider GCVS field yielded
  one star with Kepler data out of 508 targets, so widening the coordinate box
  cannot fix the power problem.
- **Kepler eclipsing binaries.** A balanced, well-powered cohort from the
  Kepler Eclipsing Binary Catalog (Kirk et al. 2016): 1,050 long-cadence curves
  from 524 systems in three morphology classes — detached (EA), semi-detached
  (EB), overcontact (EW). The catalog is a VizieR-sourced public copy; light
  curves come from MAST. This is a different classification task from the GCVS
  variable-star bins, but the same selector question on dense real light.

Raw data are not committed; `scripts/fetch_tess.py`, `scripts/fetch_kepler.py`
and `scripts/fetch_kepler_eb.py` reproduce the corpora from public sources.

## 3. Results

### 3.1 The primary test across four cohorts

![C1a replication across datasets](results/fig_claim_replication.png)

*Figure 2. Paired turning-minus-uniform difference with 95% CI at the tested
budgets (10 and 20; 40 where the budget sweep ran). Confirmatory arm: 10 nodes.
Larger budgets are shown for completeness.*

| Dataset | n | Turning − uniform (10 nodes) | 95% CI | Win rate | Verdict |
| --- | --- | --- | --- | --- | --- |
| TESS (real, dense) | 111 stars / 211 curves | **+0.156** | **[+0.009, +0.299]** | 98% | supported |
| Dense synthetic (exact labels) | 800 curves | **+0.083** | **[+0.055, +0.110]** | 100% | supported |
| Kepler GCVS quarters (real, second survey) | 42 stars / 83 curves | +0.056 | [−0.155, +0.257] | 74% | not replicated, underpowered |
| Kepler EB morphology (real, well powered) | 524 stars / 1,050 curves | +0.056 | **[−0.015, +0.120]** | 94% | not replicated |
| Full-curve reference | — | TESS 0.931 / synth 0.995 / Kepler GCVS 0.823 / Kepler EB 0.812 | — | — | — |

The 10-node difference is positive in all four cohorts and excludes zero on the
two with an adequate effect size. The two Kepler cohorts differ in what they
show. With 42 GCVS stars and slow variables on a 90-day baseline there are few
events to select and the interval spans ±0.2, so that null is explained by
power. The EB cohort is different: with 524 stars the interval is tight and
*still* crosses zero. This is a well-powered failure to replicate on a second
Kepler classification task, and it says the 10-node advantage is not a general
property of the selector — it depends on what the events need to encode.

The larger budgets make that dependence clearer. At 20 nodes the differences
are +0.121 [−0.022, +0.261] on TESS, +0.016 [−0.006, +0.031] on synthetic,
+0.092 [−0.122, +0.310] on Kepler GCVS and −0.029 [−0.097, +0.027] on Kepler
EBs; at 40 nodes the EB cohort gives −0.090 [−0.134, −0.028] with a 0% win rate,
i.e. uniform sampling wins decisively. The originally stated claim ("≤20 events
per band") fails on its own terms and reverses on the largest cohort. We keep
the original wording in `CLAIMS.md` and record every arm, rather than silently
narrowing the claim after seeing the data. The supportable statement is the
10-node one, on TESS and synthetic only.

![TESS bootstrap detail](results/fig_lowbudget.png)

*Figure 3. TESS star-level bootstrap: condition means and paired differences with
95% CI across budgets.*

### 3.2 Point estimates and the regime boundary

The pre-registered bootstrap confirms a pattern already visible in the
matched-budget gate. The gate values below come from the earlier corpus snapshots
(112 TESS curves / 51 stars for the real-light gate) and are *not* the
confirmatory numbers in Table 1.

| Regime | Budget 10: turning / uniform | All points | 64-bin dense | Chance |
| --- | --- | --- | --- | --- |
| PLAsTiCC, ~6 points/band (900 objects) | 0.578 / 0.670 | 0.696 | — | 0.20 |
| Dense synthetic (720 objects) | **0.880 / 0.729** | 0.991 | 0.899 | 0.25 |
| Dense TESS (112 curves / 51 stars) | **0.628 / 0.402** | 0.857 | 0.482 | 0.20 |

On PLAsTiCC, turning points saturate at about 3.3 extrema per band, so a larger
budget cannot be spent while uniform sampling keeps improving; at the one budget
where the cap binds for everyone (4) the selectors are within noise. That is not
evidence against compression — it is a dataset in which there is almost nothing
to compress. On dense curves the ordering reverses at low budgets: turning
points reach the full-curve ceiling with roughly 36–49 nodes, where uniform needs
80–160. Beyond that, uniform edges ahead because it keeps adding anti-aliasing
information that extrema cannot supply.

Two further claims are supported but secondary. Event features beat dense binned
curves on the same curves: 0.759 vs 0.664 on PLAsTiCC single band, 0.991 vs 0.899
on dense synthetic, and 0.857 vs 0.482 on real TESS. Cross-band colour is the
largest single feature gain: +0.056 over three paired seeds, every seed improving
(0.737 → 0.802 with dropout). Early-time skill grows monotonically with observed
fraction of the fixed window: 0.396, 0.519, 0.577, 0.756 at 25/50/75/100%.

### 3.3 Why the Kepler selector fails, and a phase-coverage repair

The EB null is a plateau, not noise: turning points reach 0.546, 0.575 and
0.607 at 10/20/40 nodes while uniform sampling climbs 0.490, 0.604 and 0.698
(full curve 0.812). A 30-replicate diagnostic on the same 524 systems
(`scripts/eb_null_diagnosis.py`) measured what the selectors keep: turning points
put 40% of their nodes in dips, but across only **1.65 distinct orbital phases**;
uniform puts 17% across 1.33. Prominence ranking spends the budget on the deepest
eclipses and misses the secondary eclipse and out-of-eclipse modulation that
distinguish detached, semi-detached and overcontact systems. Per-class scores
agree: at 10 nodes turning gets 0.682/0.638 on detached/overcontact but only
0.305 on semi-detached.

![EB mechanism and repair](results/fig_eb_phase_diagnosis.png)

*Figure 4. Left: extrema plateau while uniform and phase-spread extrema keep
gaining. Right: turning keeps dips at 1.65 orbital phases, phase-spread at 3.94.*

Spreading the same extremum rule over the orbit — the most deviant point in each
of k phase bins — keeps the dip fraction (39%) across **3.94 phases**. The
diagnostic puts it at 0.655 macro F1 at 10 nodes and 0.755 at 40. We recorded
this as a post-hoc hypothesis (C15) in `CLAIMS.md` *before* running a fresh
100-replicate confirmatory bootstrap on the same cohort:

| budget | phase − uniform | 95% CI | win rate | phase − turning |
| --- | --- | --- | --- | --- |
| 10 | **+0.171** | **[+0.110, +0.241]** | 100% | +0.115 [+0.052, +0.171] |
| 20 | +0.122 | [+0.074, +0.178] | 100% | +0.151 [+0.092, +0.218] |
| 40 | +0.060 | [+0.020, +0.090] | 100% | +0.150 [+0.110, +0.200] |

Phase means are 0.661/0.727/0.758 at 10/20/40 nodes, so the repair recovers
nearly all of the 0.812 full-curve skill by 20–40 nodes at a small fraction of
the samples. A period-shuffle control confirms the mechanism: giving the
selector another star's period yields **0.415**, below uniform (0.494) and far
below the true-period 0.655. The gain is orbital alignment, not point spreading.
Finally, the repair does not need a catalog: substituting the project's
alias-aware period estimate from the light curve alone gives **0.661**
[0.622, 0.711], on par with catalog periods (0.655) even though only 16% of
estimates match the catalog within 5% or a harmonic. What the selector needs is
a fold coherent with the light, not the exact orbital value (Figure 6).

A budget sweep from 5 to 40 nodes (30 replicates) shows the phase advantage is
largest where compression matters most: phase/uniform is 0.573/0.376 at 5
nodes, 0.653/0.437 at 8, 0.695/0.550 at 15 and 0.755/0.696 at 40, against a
0.808 full-curve reference. Eight phase-spread nodes already match ten, and
every phase/uniform interval pair is separated (Figure 7).

![Phase-aware budget sweep](results/fig_phase_budget_sweep.png)

*Figure 7. Macro F1 against node budget on the EB cohort for phase-spread
extrema and uniform sampling, with 95% CIs and the full-curve reference.*

![Phase selector period conditions](results/fig_phase_periods.png)

*Figure 8. Macro F1 at 10 nodes on the EB cohort: uniform, phase with shuffled,
catalog and estimated periods. Only incoherent folding loses to uniform.*

This is an **in-cohort confirmation of a hypothesis generated from
the null**, not an independent replication: the selector uses a period that the
catalog supplies, and the boundary it reveals is phase coverage rather than
sparsity itself.

An independent-dataset check on the other real survey was therefore run
(`scripts/lowbudget_claim_tess_phase.py`, 100 replicates, 105 TESS stars with
usable GCVS periods). There the phase selector is **neutral** against plain
turning: phase−turning is +0.016 [−0.092, +0.158] at 10 nodes and +0.006
[−0.125, +0.134] at 20, while phase−uniform is +0.138 [−0.023, +0.263] and
+0.118 [−0.036, +0.239]. Both selectors lead uniform, but the period-available
TESS subset (198 curves) has an interval crossing zero, unlike the full cohort
used for C1a. The repair therefore helps specifically where prominence ranking
clusters dips, and is not a universal improvement over ordinary turning points
(Figure 5).

![Phase repair across surveys](results/fig_phase_generalization.png)

*Figure 5. Paired phase-minus-uniform and phase-minus-turning differences with
95% CI. The repair is large on EB morphology and neutral on TESS variable stars.*

### 3.4 Robustness checks

Three checks were run after the main results. First, the phase selector was
put through the same physical-invariance gate the project applies to every
representation (C12). With the catalog period transformed alongside the data,
time dilation ×2, compression ×0.37, shift +137 d and two amplitude changes all
select the *identical* ten indices across 200 EB curves; decimation and point
repetition preserve phase coverage exactly (`results/phase_invariance.json`).
The repair measures the light, not the observing cadence.

Second, a multiplicity sensitivity check. Treating the budget sweep within each
dataset as one family and applying Holm's correction to normal approximations
of the bootstrap differences, the synthetic 10-node effect survives (adjusted
p ≈ 9e-9) and all three EB phase-repair budgets survive (≤ 8e-4). The TESS
budget-10 effect does **not**: nominal p ≈ 0.035 becomes 0.11. The pre-registered
confirmatory arm was budget 10 only, so this caveat concerns treating the
exploratory budgets as a family rather than the registered test itself; we
report it because it bounds how strongly the TESS result can be stated.

Third, a nonparametric leave-one-star-out test on TESS: train on all other
stars, score each held-out star's curves at 10 nodes. Turning wins on 50 stars,
loses on 21 and ties on 40 (sign p = 0.0008, Wilcoxon p = 0.0066; mean per-star
accuracy 0.732 vs 0.584). The TESS advantage holds across individual stars, not
only inside aggregate cross-validation folds.

A fourth check asked whether the EB model actually uses the eclipses, by
deleting a whole ±0.05 phase window around the primary eclipse, the secondary
eclipse, or a matched random window, and comparing per-curve probabilities of
the true class with star-bootstrap intervals. The ordering follows physics
(primary +0.0084, random +0.0048, secondary +0.0024) but every interval includes
zero, so the audit is suggestive at best; a weaker deletion of only the ten
selected samples showed no effect at all. We record it as inconclusive rather
than as support for the audit hypothesis (C16).

## 4. What does not work

Reporting these matters as much as the positive result; they bound the claim.

- **Graph neural networks.** A hierarchical GNN (GINE per band → band attention →
  head) loses on sparse PLAsTiCC (0.649 vs 0.756), ties or loses on dense TESS
  with a like-for-like class set (0.768/0.839/0.913 vs 0.806/0.834/0.909 at
  40/160/full nodes), and loses narrowly on dense synthetic (0.964 vs 0.975).
  This is a data-scale statement: the graph adds about +0.045 over band tokens
  alone, but a few hundred labelled objects are not enough for message passing
  to beat engineered features.
- **Event-token transformer.** Relative-time attention, dilation- and
  permutation-invariant by construction, reaches 0.814 ± 0.090 on TESS against
  0.903 for features. A third small-data loss for learned sequence models here.
- **JEPA pretraining.** Masked-block latent prediction on 2,500 unlabeled
  sequences drives the loss to 0.000 by epoch 5 without embedding collapse — the
  pretext task is too easy. Fine-tuning gives 0.737 ± 0.128, below the 0.814
  supervised transformer.
- **Multi-scale persistence features.** TESS 0.751 vs 0.903 single-scale;
  PLAsTiCC 0.429 vs 0.718; combining both sets adds +0.011, within noise.
- **Physical invariance.** The multi-scale graph fails time dilation (scales
  0.5–1.7) because it uses absolute day scales; event features pass unit changes
  but fail decimation (0.511); dense bins pass all probes. An accuracy result
  without this gate is not interpretable (`results/invariance_report.json`).
- **Attribution is not necessity.** Exact band Shapley and retrain-without-band
  necessity disagree: Spearman ρ = +0.14 (n = 6, p = 0.79), with `z` high in
  Shapley but +0.018 after retraining. This reproduces the literature's warning
  that plausible attribution can fail to identify what a model needs [S9–S11].
- **Learned period estimation.** On clean synthetic light, Lomb–Scargle wins
  (0.15–0.17 d error vs GNN 0.21–0.46 d). On real TESS the physical, alias-aware
  rule reaches 65% within 5% of the catalogue, against 0.51 for an argmax
  posterior and 0.59 for a generative selector; both posteriors are overconfident.
  Only under non-stationary cloud cover does the ranking reverse (GNN R² 0.892
  vs Lomb–Scargle −0.03).
- **Cross-survey transfer.** TESS → Kepler zero-shot reaches 0.478 against 0.25
  chance, but pooling surveys hurts (0.828 vs 0.879 Kepler-only) and per-survey
  z-scoring does not fix it.

A related boundary: with 13 PLAsTiCC classes the model reaches 0.473 clean and
0.404 with dropout against 0.077 chance; rare classes collapse. The headline
result is a five-class statement.

## 5. Discussion

The result is about *selection*, not about graphs being magical. Turning points
are the best of the three selectors only where a curve has many samples and real
extrema to find. The event summary itself is the larger win: on the same points,
event features beat all-point HVG degree descriptors by about 0.22. This
reconciles the literature's disagreement between all-point descriptors [S5] and
learned graph representations [S7] in our setting: what matters first is what is
kept and how it is summarized, not the learner on top.

The 20-node failure is informative. It suggests the advantage of extrema is
front-loaded: the first few events capture the shape, after which uniform
sampling buys anti-aliasing that turning points cannot. Reporting only the
10-node arm would overstate the result; reporting the 20-node arm as a failure is
the reason to keep a claim ledger.

The two Kepler nulls have different explanations and both matter. The GCVS
quarters are underpowered (42 stars); we added 524 eclipsing binaries specifically
to resolve that, and the tight interval [−0.015, +0.120] still includes zero. The
EB diagnostic then showed what the extra stars were telling us: the failure is
not a lack of power but a lack of *phase coverage*. Extrema ranked by prominence
concentrate on the deepest eclipses; morphology needs the secondary eclipse and
the modulation between them. Spreading extrema across the orbit fixes the task
without changing the budget, which suggests the boundary is not "extrema versus
uniform" but "does the selector cover the phases that carry the label?". This is
a post-hoc explanation confirmed on the same cohort; the independent TESS check
found phase neutral against turning, so the repair is specific to the clustering
regime rather than a universal improvement. We do not claim a general advantage
over ordinary turning points.

Measuring coverage across both surveys sharpens this. Turning points cluster
their dips into 1.58 phase bins on TESS and 1.65 on Kepler EBs
(`scripts/phase_coverage_surveys.py`), so the clustering is *universal*, not
Kepler-specific. What differs is what each task needs from those phases: TESS
variable-star class rides on period, amplitude shape and asymmetry, which
extrema already capture, whereas EB morphology rides precisely on the eclipse
phases that prominence ranking collapses. Phase coverage explains the EB repair;
task dependence explains the cross-survey difference.

Limitations are substantial. TESS labels are broad GCVS bins, not
astrophysically vetted per-curve classes; TESS is single-band; the real-light
GCVS corpus is small; the gate and the bootstrap use different corpus snapshots;
the classifier changes with sample size; and the Kepler EB task uses a different
label taxonomy from TESS. No absence claim is made beyond the searched literature
indexes. These are reasons to treat the effect size as provisional and the
generalization as bounded.

## 6. Conclusion

With a pre-registered claim and a fixed protocol, keeping ten turning points per
dense light curve beats keeping ten uniformly spaced samples by 0.156 macro F1
on real TESS light and by 0.083 on dense synthetic curves, with confidence
intervals excluding zero and win rates of 98% and 100%. Two Kepler cohorts give
a positive but smaller +0.056: one underpowered, the other well powered with a
tight interval that includes zero. The cause on Kepler is that prominence-ranked
extrema cover only 1.65 orbital phases; spreading the same extrema over the orbit
wins by 0.171 at 10 nodes and recovers nearly all full-curve skill by 20–40
nodes. The broader ≤20-node claim fails everywhere for plain turning points.
Learned graph and sequence models do not improve on the feature model at this
scale, and attribution does not establish necessity. The supportable contribution
is narrow and auditable: at a 0.5% sample budget, sparse extrema are the right
points to keep when they cover the phases that carry the label — which holds for
variable-star class on TESS, for dense synthetic curves, and, after a phase-aware
repair, for eclipsing-binary morphology in Kepler. Phase spreading is neutral on
TESS, so it is a repair for a specific failure mode rather than a replacement for
ordinary turning-point selection. A star-level sign test supports the TESS
result (50 wins to 21 losses, p = 0.0008), while a Holm sensitivity check shows
it does not survive if the three exploratory budgets are treated as one family;
both facts belong to the result.

## Data and code

All code is MIT licensed at <https://github.com/adeerkhan/quantification>. Raw
survey data are not committed; fetch scripts and manifests reproduce them. Every
reported number is under `results/`, every claim with status, evidence and
falsifier is under `CLAIMS.md`, and `MILESTONE.md` is the decision view. The
figure gallery, including LYNX-style object-level views, is embedded in
`README.md`.

## References

- [S1] Analysis of pulsating variable stars using the visibility graph
  algorithm. PLoS ONE, 2021. DOI 10.1371/journal.pone.0259735.
- [S2] On machine-learned classification of variable stars with sparse and noisy
  time-series data. ApJ, 2011. DOI 10.1088/0004-637x/733/1/10.
- [S3] Featureless classification of light curves. MNRAS, 2015. DOI
  10.1093/mnras/stv1181.
- [S4] Lacasa et al. From time series to complex networks: the visibility graph.
  PNAS, 2008. DOI 10.1073/pnas.0709247105.
- [S5] Graph-based light-curve features for robust transient classification.
  OJAp, 2026. DOI 10.33232/001c.159506; arXiv:2510.17721.
- [S6] Accurate and auditable ECG classification via visibility graph neural
  networks. arXiv:2610.41795, 2026 (preprint).
- [S7] AvgNet: adaptive visibility graph neural network and its application in
  modulation classification. IEEE TNSE, 2022. DOI 10.1109/tnse.2022.3146836.
- [S8] Visibility graph for time series prediction and image classification: a
  review. Nonlinear Dynamics, 2022. DOI 10.1007/s11071-022-08002-4.
- [S9] Illusion of explainability: a sanity check for spectral band attribution
  in satellite time-series crop classification. arXiv:2611.19889, 2026 (preprint).
- [S10] Impossibility theorems for feature attribution. PNAS, 2024. DOI
  10.1073/pnas.2304406120.
- [S11] Local explanations via necessity and sufficiency: unifying theory and
  practice. Minds and Machines, 2022. DOI 10.1007/s11023-022-09598-7.
- [S12] Faith-Shap: the faithful Shapley interaction index. arXiv:2203.00870,
  2022 (preprint).
- [D1] Kirk et al. Kepler Eclipsing Binary Stars VII: the catalog of eclipsing
  binaries found in the entire Kepler data set. AJ 151, 68, 2016. DOI
  10.3847/0004-6256/151/3/68. VizieR-sourced copy used for morphology labels.

The full evidence packet, with search queries, read depth and source status, is
in `outputs/.drafts/sparse-light-graphs-scholarly.md`.

## Appendix A: claim ledger

The complete ledger (`CLAIMS.md`) records 15 claims. In brief: **supported** —
C1a (partial: TESS and synthetic, not Kepler), C2 (event features beat bins),
C3 (colour gain), C8 (clouds reverse period ranking), C9 (physical period rule),
C12 (invariance gate), C14 (early-time skill), C15 (phase-spread repair on EBs,
neutral on TESS); **partially supported** — C1 (≤20 nodes), C10 (cross-survey
transfer); **refuted or not applicable** — C4 (turning on sparse PLAsTiCC), C5
(Shapley as necessity), C6 (GNN at this scale), C7 (learned periods on clean
light), C11 (multi-scale features), C13 (JEPA pretraining).
