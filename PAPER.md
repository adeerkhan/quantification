# Turning points beat uniform sampling at 10 nodes per light curve: a pre-registered, three-dataset test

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
replicated* on 42 Kepler stars (**+0.056**, CI **[−0.155, +0.257]**, win rate
74%): the direction agrees but the sample is too small and Mira-heavy to resolve
the effect. The originally stated ≤20-node claim fails on its 20-node arm on
every dataset, so we report the narrower result rather than moving the goalpost.
A companion set of negative results — GNNs, an event-token transformer, JEPA
pretraining, multi-scale persistence features, band-Shapley necessity and learned
period estimation — bounds what the representation does and does not buy.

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
budget axis is not confounded with object difficulty.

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
- **Kepler.** Long-cadence quarter curves from GCVS variables, 83 curves from 42
  stars in four classes (Delta Scuti, eclipsing, Mira, RR Lyrae). This is a second
  real survey with a different instrument, bandpass and ~90-day baseline. The
  sample is Mira-heavy and small.

Raw data are not committed; `scripts/fetch_tess.py` and `scripts/fetch_kepler.py`
reproduce the corpora from public sources.

## 3. Results

### 3.1 The primary test across three datasets

![C1a replication across datasets](results/fig_claim_replication.png)

*Figure 2. Paired turning-minus-uniform difference with 95% CI at budgets 10 and
20. Confirmatory arm: 10 nodes. The 20-node arm is shown for completeness.*

| Dataset | n | Turning − uniform (10 nodes) | 95% CI | Win rate | Verdict |
| --- | --- | --- | --- | --- | --- |
| TESS (real, dense) | 111 stars / 211 curves | **+0.156** | **[+0.009, +0.299]** | 98% | supported |
| Dense synthetic (exact labels) | 800 curves | **+0.083** | **[+0.055, +0.110]** | 100% | supported |
| Kepler (real, second survey) | 42 stars / 83 curves | +0.056 | [−0.155, +0.257] | 74% | not replicated at current power |
| Full-curve reference | — | TESS 0.931 / synth 0.995 / Kepler 0.823 | — | — | — |

The effect at 10 nodes is positive in all three datasets and excludes zero on
the two with adequate power. Kepler's interval spans roughly ±0.2: with 42 stars
and slow Mira variables on a 90-day baseline, there are few events to select and
the star-level resample is noisy. We record this as a failure to replicate by
power, not a refutation; the sign agrees with the other two.

The 20-node arm is +0.121 [−0.022, +0.261] on TESS, +0.016 [−0.006, +0.031] on
synthetic, and +0.092 [−0.122, +0.310] on Kepler. It does not clear zero
anywhere. The originally stated claim ("≤20 events per band") therefore fails on
its own terms. We keep the original wording in `CLAIMS.md` and record which arm
passed, rather than silently narrowing the claim after seeing the data. The
supportable statement is the 10-node one.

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

The Kepler null is a power statement. Three datasets agree in sign, two reach
significance. Adding stars — for example from the Kepler Eclipsing Binary
Catalogue with known periods — is the targeted way to settle it; until then the
third replication is recorded as unresolved.

Limitations are substantial. TESS labels are broad GCVS bins, not
astrophysically vetted per-curve classes; TESS is single-band; the real-light
corpus is small; the gate and the bootstrap use different corpus snapshots; and
the classifier changes with sample size. No absence claim is made beyond the
searched literature indexes. These are reasons to treat the effect size as
provisional, not reasons to discard the direction.

## 6. Conclusion

With a pre-registered claim and a fixed protocol, keeping ten turning points per
dense light curve beats keeping ten uniformly spaced samples by 0.156 macro F1
on real TESS light and by 0.083 on dense synthetic curves, with confidence
intervals excluding zero and win rates of 98% and 100%. The same direction holds
on Kepler but is unresolved at 42 stars. The broader ≤20-node claim fails on its
20-node arm everywhere. Learned graph and sequence models do not improve on the
feature model at this scale, and attribution does not establish necessity. The
supportable contribution is a narrow, auditable one: at a 0.5% sample budget on
dense light, the extrema are the right points to keep.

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

The full evidence packet, with search queries, read depth and source status, is
in `outputs/.drafts/sparse-light-graphs-scholarly.md`.

## Appendix A: claim ledger

The complete ledger (`CLAIMS.md`) records 14 claims. In brief: **supported** —
C1a (partial: 2 of 3 datasets), C2 (event features beat bins), C3 (colour gain),
C8 (clouds reverse period ranking), C9 (physical period rule), C12 (invariance
gate), C14 (early-time skill); **partially supported** — C1 (≤20 nodes), C10
(cross-survey transfer); **refuted or not applicable** — C4 (turning on sparse
PLAsTiCC), C5 (Shapley as necessity), C6 (GNN at this scale), C7 (learned periods
on clean light), C11 (multi-scale features), C13 (JEPA pretraining).
