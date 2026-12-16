# Milestone: sparse event graphs for light curves (2026-12-09)

Snapshot of what exists, what it shows, what is weak, and what to do next.
Detailed results live in the main README; this file is the decision view.
The write-up is `PAPER.md` (draft); the audit trail is `CLAIMS.md`.

## What was built

- **Quantify** (`src/quantification/quantify.py`): robust normalization, noise-aware
  turning points, support nodes across gaps, natural-visibility edges.
- **Represent** (`features.py`): 26 interpretable event features per curve, plus
  a 64-bin dense baseline.
- **Multi-band** (`multiband.py`): six passbands as channels, band dropout,
  cross-band colour features, exact band Shapley; `selection.py` adds
  matched-budget node selection and all-point HVG descriptors.
- **Models**: gradient-boosted trees (headline), random forest for small N,
  hierarchical GNN (`gnn.py`: GINE per band → band attention → head).
- **Experiments**: synthetic near/far demo, PLAsTiCC single-band and six-band,
  matched-budget gate on PLAsTiCC / dense synthetic / dense real TESS,
  band-necessity audit, GNN training.
- **Audits**: waveform deletion (synthetic), band Shapley vs retrain-without-band.
- **Literature**: validated evidence packet (`outputs/.drafts/`, 12 sources).

## Headline numbers

| Experiment | Result |
| --- | --- |
| Synthetic near/far (seed 0) | event 0.994 / 0.736 vs binned 0.873 / 0.721 |
| PLAsTiCC single band | event 0.759 vs binned 0.664 (chance 0.20) |
| PLAsTiCC six bands, colour + dropout | **0.802** (event-only 0.737) |
| PLAsTiCC six bands, clean | 0.761 |
| Single band alone | 0.44 (Y) … 0.62 (u) |
| Gate, PLAsTiCC (~6 pts/band) | turning saturates at ~3.3 nodes; uniform wins at higher budgets; all-point 0.696 |
| Gate, dense synthetic | turning **0.880** vs uniform 0.729 at 10 nodes; ~0.98 at 36–49 vs uniform 0.994 at 80 |
| Gate, dense TESS (112 curves, 51 stars) | turning **0.628** vs uniform 0.402 at 10 nodes; 0.800 vs 0.775 at 160; all-point 0.857 |
| All-point HVG descriptors | 0.478 on the same PLAsTiCC objects (event features 0.696) |
| Band Shapley vs retrain necessity | Spearman **ρ = +0.14** (n = 6, p = 0.79); `z` high-Shapley but +0.018 after retrain |
| Hierarchical GNN | PLAsTiCC: hybrid 0.649 ± 0.008 vs GBDT 0.756. Dense synthetic: 0.964 vs 0.975. Dense TESS (like-for-like, 4 classes): 0.768/0.839/0.913 vs 0.806/0.834/0.909 at 40/160/full nodes — ties at best |
| TESS → PLAsTiCC transfer | pretrained 0.632 ± 0.028 vs scratch 0.639 ± 0.017: no gain |
| Intervention audit | reverse −0.080; stretch / rest-frame **exactly 0** (scale-invariant features); shuffle −0.226 |
| 13-class PLAsTiCC | clean 0.473, dropout 0.404 (chance 0.077); rare classes collapse, dropout hurts |
| Cross-survey TESS → Kepler | zero-shot 0.478 vs chance 0.25; pooled 0.828 vs Kepler-only 0.879 (pooling hurts). Per-survey z-scoring: pooled 0.868, zero-shot 0.325 — standardization is not the fix |
| Earth-light content recovery | all-point 1.000; 10-node event graph 0.98–1.00 (chance 0.20) — content is colour-carried, sparsity is not the bottleneck |
| Earth-light patchiness (temporal content) | all-point 0.906 (chance 0.33); at 10 nodes uniform 0.788 > hybrid 0.717 > turning 0.626; turning only ahead at 40 (0.880 vs 0.875) |
| Hybrid selector (½ turning + ½ fill) | fails: dominated on TESS (10 nodes 0.511 vs turning 0.628) and on patchiness (0.717 vs uniform 0.788); split budget dilutes both |
| Earth-light full density (GPU) | content: features 1.000 vs GNN 0.998; patchiness: features **0.915** vs GNN 0.804 — more compute does not beat the right summary |
| Earth-light rotation period (GPU) | 0.5% noise: GNN 0.21 d / R² 0.991, features 0.23, **Lomb–Scargle 0.15**; 2% noise: GNN 0.46, features 0.51, **LS 0.17** — the classical periodogram wins |
| Real TESS period check | only **54% within 5%** of the GCVS catalogue; 22% at a harmonic; eclipsing binaries off by a factor (median 0.50) |
| Harmonic/alias-aware period fix | real TESS within-5% **0.57 → 0.65** (recoverable 0.59 → 0.67); 12 fixed, 4 broken; eclipsing half-periods repaired, Cepheids protected by an unequal-depth rule |
| Probabilistic period selector | fails calibration: argmax 0.51, top-2 0.62; 100 of 103 curves at ≥95% confidence are right 53% of the time — the folded-profile likelihood is misspecified |
| Generative (harmonic-evidence) selector | 0.59 within 5%, still all ≤95% confidence; Fourier bases nest harmonics so P vs 2P is unidentifiable — the physical rule (0.65) remains the best |
| Multi-scale persistence graph | tabular summaries do not add: TESS 0.751 vs 0.903 single-scale, PLAsTiCC 0.429 vs 0.718; both-sets +0.011 (within noise). The layered graph is kept as a representation for message passing |
| Invariance gate | multi-scale graph **fails** time dilation (0.5–1.7) — absolute day scales; event features pass units but **fail decimation** (0.511); dense bins pass all |
| Event-token transformer | relative-time attention, dilation- and permutation-invariant by construction; TESS 0.814 ± 0.090 vs 0.903 features — third small-data loss |
| JEPA pretraining | masked-block latent prediction on 2500 unlabeled sequences: loss collapses to 0.000 by epoch 5 without embedding collapse (task too easy), fine-tune **0.737 ± 0.128** vs 0.814 supervised — no gain at this scale |
| Low-budget claim, star bootstrap | TESS 111 stars +0.156 [+0.009, +0.299] 98%; synthetic +0.083 [+0.055, +0.110] 100%; Kepler GCVS 42 stars +0.056 [−0.155, +0.257] 74% (underpowered); **Kepler EB morphology 524 stars +0.056 [−0.015, +0.120] 94%, uniform wins at 20/40** — C1a supported on TESS+synthetic, not replicated on either Kepler task; **phase-spread repair (C15): phase−uniform +0.171 [+0.110, +0.241] at 10, 100% win rate, post-hoc in-cohort; independent TESS check neutral (phase−turning +0.016 [−0.092, +0.158], CI crosses zero)** |
| Period with changing clouds (GPU) | **GNN 0.74 d / R² 0.892**, features 0.76 / 0.885, **LS 1.87 d / R² −0.03** — non-stationary clouds reverse the ranking |
| Early-time classification | 0.396 / 0.519 / 0.577 / 0.756 at 25 / 50 / 75 / 100% of the window |
| Next turning-point forecast | sparse PLAsTiCC: dt MAE 5.05 d vs 12.29 median; kind 0.90 vs 0.90 alternation. Dense TESS: kind trivial (alternation), dt no better than median (0.42 vs 0.40 d) |

## Analysis: what this says

- **The representation is the win, not the sparsity per se.** Event features beat
  binned curves everywhere and beat HVG degree descriptors by 0.22 on the same
  points. Turning points are the best *selector* when curves are dense, and they
  saturate once all extrema are captured.
- **Sparsity is regime-dependent.** It pays where there is something to compress
  (dense synthetic and dense real TESS at low budgets) and is untestable on
  PLAsTiCC, whose median band has 6 points. Any claim must name the regime.
- **Small-data GNNs lose.** The graph adds +0.045 over band tokens alone, but
  630 training objects are not enough for message passing to beat engineered
  features. That is a data-scale statement, not an architecture verdict.
- **Attribution is not necessity.** Independent of our model, the literature
  (S9, S10, S11) establishes that plausible, faithful attributions can fail to
  identify features a task needs. Our audit reproduces this across models
  (ρ = −0.26 event-only, +0.14 with colour): no agreement either way.
- **The specific gap is open.** Searches found no light-curve VG work with
  matched-budget node selection; the closest prior art (S5) uses all-point
  HVG/DHVG/W-HVG descriptors on MANTRA. Turning-point-only graphs are used for
  ECG (S6) but not for light curves.

## What is weak (be suspicious here)

- TESS sample: 51 stars, five broad GCVS bins, about one sector per star,
  ±0.1 fold spread. Better than the first 28-star pass but still small.
- TESS labels are catalog bins, not astrophysically vetted per-curve classes.
- The GNN conclusion on PLAsTiCC is about 900 objects; the TESS comparison has
  only 109 curves and its GNN-vs-feature gaps (0.03–0.05) are within one σ.
- The budget gate compares event features only (colour not ablated there).
- Seed noise on PLAsTiCC is ±0.03; single-split results should not be over-read.
- PLAsTiCC covers 5 of 14 classes, no redshift; TESS is single-band.

## Next, in order

1. **Scale the TESS corpus** (done to 112 curves / 51 stars), rerun the gate
   (done: turning leads at every budget but 80), then retrain the GNN there
   (done: like-for-like it ties the feature model at best). Next: more sectors
   per star and per-class analysis to tighten ±0.1.
2. **Early-time forecasting**: done in first form on both regimes. Sparse
   PLAsTiCC: timing predictable (5.05 d MAE vs 12.29), kind not. Dense TESS:
   kind trivial from alternation, timing no better than the median interval.
   The boundary is event irregularity, not data density.
3. **Harden the attribution protocol** before claiming "auditable": two
   aggregations, two training runs, retrain a few subsets (S9's recommendation).
4. **Publish**: add LICENSE, create the GitHub repo (currently local-only).
5. **Improve the PLAsTiCC model**: 14 classes, per-band `flux_err` features,
   per-class analysis, and an exact budget-3 comparison at equal realized nodes.

## How to improve the method itself

- **Node selection**: turning points + highest-degree fill was never tried; it
  could combine the low-budget strength of extrema with the anti-aliasing that
  uniform sampling adds at larger budgets.
- **Colour on the graph**: the GNN sees only per-band log median flux; feeding
  the 15 colour ratios as band-token or edge features is untested.
- **Models**: test VG descriptors vs GNN on identical graphs at matched data
  (the literature's own unresolved disagreement, S5 vs S7).
- **Data**: use `flux_err` as sample weights (implemented, off by default) and
  as uncertainty-aware edge features.
- **Audits**: phase deletion/scrambling, period rescaling by (1+z), and a
  synthetic control where the necessary band is known.
