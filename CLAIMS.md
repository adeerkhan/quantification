# Claim ledger

Every claim this project makes, its status, its evidence, and what would
falsify it. Status values: **supported** (replicated, outside noise),
**suggestive** (direction consistent but inside noise), **refuted** (tested and
lost), **pending** (queued or not yet tested). Updated 2026-12-15.

| # | Claim | Status | Evidence | Falsifier / next test |
| --- | --- | --- | --- | --- |
| C1 | On dense real light with ≤20 events per band, turning-point selection beats uniform subsampling at the same budget | **partially supported** | 111 stars / 211 curves: budget 10 **+0.156, 95% CI [+0.009, +0.299]**, win rate **98%** (supported); budget 20 +0.121 [−0.022, +0.261], 94% (not supported); budget 40 +0.096 [−0.013, +0.222]; full curve 0.931 | As stated (≤20) it fails at budget 20. The 10-node arm is supported; the claim must be narrowed to "at 10 nodes" or the 20-node arm needs more stars |
| C1a | At 10 events per curve (~0.5% of the samples), turning points beat uniform sampling | **supported on TESS + synthetic; not replicated on either Kepler dataset** | TESS (111 stars): +0.156 [+0.009, +0.299], 98%; **leave-one-star-out nonparametric check: 50 wins / 21 losses / 40 ties, sign p = 0.0008, Wilcoxon p = 0.0066**. Dense synthetic (800 curves): +0.083 [+0.055, +0.110], 100%. Kepler GCVS quarters (42 stars, 83 curves): +0.056 [−0.155, +0.257], 74% (wide CI). Kepler EB morphology (524 stars, 1050 curves): +0.056 [−0.015, +0.120], 94% — tight CI still crosses zero; uniform wins at budget 20 (−0.029 [−0.097, +0.027]) and 40 (−0.090 [−0.134, −0.028], 0% win rate). Sensitivity: if the 3-budget sweep is treated as one family, Holm raises TESS budget-10 p from 0.035 to 0.11 (synthetic survives at 9e-9) | Well-powered failure to replicate on Kepler EB morphology. C15 shows *why*: extrema cluster dips into 1.65 orbital phases; phase-spread extrema restore the advantage (+0.171 over uniform at 10 nodes), so the boundary is phase coverage, not sparsity itself. The pre-registered confirmatory arm was budget 10 only; the Holm result applies to treating the exploratory budget sweep as a family |
| C2 | Event summaries beat dense binned curves on the same curves | **supported** | PLAsTiCC single band 0.759 vs 0.664 (3 seeds); TESS full-length 0.857 vs 0.482 | A dense-baseline win on a third dataset with identical splits |
| C3 | Cross-band colour is the largest single feature gain | **supported** | +0.056 mean over 3 paired seeds, every seed improves (0.737 → 0.802 dropout) | Paired ablation on new data showing no gain |
| C4 | Turning points compress sparse multi-band PLAsTiCC | **refuted / n.a.** | PLAsTiCC bands have ~6 points; turning saturates at ~3.3 nodes; uniform wins at higher budgets | Only testable where bands have many points |
| C5 | Band attribution is necessity | **refuted** | Shapley vs retrain-without-band Spearman +0.14; z high-Shapley but dispensable | — |
| C6 | A hierarchical GNN beats the feature model | **refuted at this scale** | PLAsTiCC 0.649 vs 0.756; TESS like-for-like 0.768/0.839/0.913 vs 0.806/0.834/0.909 | Re-test if labelled data grows by ~10× |
| C7 | Learned period estimators beat Lomb–Scargle on clean light | **refuted** | LS 0.15–0.17 d vs GNN 0.21–0.46 d; LS wins both noise levels | — |
| C8 | Changing clouds reverse the period ranking | **supported (synthetic)** | With daily cloud cover, LS R² −0.03 vs GNN 0.892 | Real light with known varying clouds |
| C9 | The physical rule beats probabilistic period selectors on real TESS | **supported** | 0.65 vs posterior 0.51 and generative 0.59; both posteriors overconfident | A properly calibrated generative model (GP) beating 0.65 |
| C10 | Event graphs transfer across surveys | **suggestive** | TESS→Kepler zero-shot 0.478 vs chance 0.25; pooling hurts (0.828 vs 0.879); z-scoring doesn't fix it | Adapted transfer beating in-survey on Kepler |
| C11 | Multi-scale persistence features add signal | **refuted** | TESS 0.751 vs 0.903; PLAsTiCC 0.429 vs 0.718; combined +0.011 (within noise); gate shows time-dilation failure (absolute day scales) | Relative-scale version passing the invariance gate first |
| C12 | Estimators need physical invariance before accuracy counts | **supported** | Multi-scale graph fails time dilation; event features fail decimation; bins pass all; **phase-spread selector passes all seven transforms exactly under a period-aware gate (identical index sets for dilation/compression/shift/amplitude; identical phase coverage under decimation/repetition)** | — |
| C13 | JEPA pretraining improves the event transformer at this data scale | **refuted** | loss collapses to 0.000 by epoch 5 without embedding collapse; fine-tune 0.737 vs 0.814 supervised | Anti-collapse (VICReg) + ≥10× unlabeled sequences |
| C14 | Early-time skill grows with observed fraction and is usable at the peak cut | **supported** | 0.396 / 0.519 / 0.577 / 0.756 at 25/50/75/100% of the 150-day window | — |
| C15 | Phase-spread extrema (one most-deviant point per orbital-phase bin) beat uniform sampling at 10 nodes on Kepler EB morphology, and are at least as good as plain turning elsewhere | **supported on the EB cohort (post-hoc, in-cohort); neutral on TESS** | Diagnostic (30 reps): phase_10 0.655 vs turning 0.542 vs uniform 0.490; turning keeps 40% dips in 1.65 orbital phases, phase keeps 39% in 3.94. Confirmatory 100-rep bootstrap (524 stars): phase−uniform at 10 **+0.171 [+0.110, +0.241]**, 100% win rate; at 20 +0.122 [+0.074, +0.178]; at 40 +0.060 [+0.020, +0.090]; phase−turning at 10 +0.115 [+0.052, +0.171]. Means 0.661/0.727/0.758 vs uniform 0.490/0.604/0.698; full 0.812. Period-shuffle control (30 reps, 10 nodes): true periods 0.655, shuffled periods **0.415** (worse than uniform 0.494), so the gain comes from real orbital alignment, not point spreading. Estimated periods (the project's alias-aware rule, no catalog): 0.661, even though only 16% match the catalog within 5% (or harmonic) — the selector needs a fold coherent with the light, not the catalog's exact value. Exploratory budget sweep (30 reps): phase/uniform = 0.573/0.376 at 5 nodes, 0.653/0.437 at 8, 0.655/0.490 at 10, 0.695/0.550 at 15, 0.725/0.599 at 20, 0.755/0.696 at 40 (full 0.808) — the advantage is largest at the smallest budgets and every interval pair is separated. Independent TESS check (105 stars with usable periods, 198 curves): phase−uniform +0.138 [−0.023, +0.263] and phase−turning +0.016 [−0.092, +0.158] — phase is neutral vs turning there, and the smaller period-available subset crosses zero | Cross-survey coverage measurement (`results/phase_coverage_surveys.json`): turning points cluster dips into 1.58 phase bins on TESS and 1.65 on Kepler EBs — the clustering is universal, yet turning wins on TESS and loses on EBs. So phase coverage explains the EB *repair* (phase selector recovers 2.74 bins on TESS, 3.94 on EBs) but not the cross-survey *difference*; the difference is what the task's label needs from the phases. Phase selector passes the physical-invariance gate exactly (`results/phase_invariance.json`). TESS falsifier met on the subset, so no general advantage over plain turning is claimed. Holm sensitivity: all three EB budgets survive (adjusted p ≤ 8e-4); TESS does not. The repair is specific to the regime where prominence ranking clusters dips; a third dataset with that clustering would test the boundary |

| C16 | On Kepler EBs, deleting the primary eclipse hurts morphology classification more than deleting the secondary or a matched random window | **suggestive (inconclusive)** | Paired per-curve P(true class), whole ±0.05 phase window deleted, star-bootstrap CI: primary +0.0084 [−0.0073, +0.0238], random +0.0048 [−0.0026, +0.0134], secondary +0.0024 [−0.0075, +0.0132]. Ordering as physics predicts, every CI crosses zero (star sign fractions 0.53/0.43/0.44). A weaker version deleting only the ~10 selected samples showed no effect (−0.0015 [−0.0133, +0.0103]) | Needs ~4× more stars or a lower-variance metric; any CI excluding zero in the predicted direction would confirm, a reversed ordering would refute |

## The headline claim (C1)

The bootstrap was run three times as the star count grew. At **111 stars / 211
curves** the 10-node difference is **+0.156**, 95% CI **[+0.009, +0.299]**,
win rate **98%** — the interval excludes zero. The 20-node arm is +0.121
[−0.022, +0.261] and does not. So:

- **C1a (10 nodes) is supported on TESS and dense synthetic, but not on either
  Kepler dataset**: TESS +0.156 [+0.009, +0.299] (98% win rate, 111 stars),
  synthetic +0.083 [+0.055, +0.110] (100% win rate, 800 curves), Kepler GCVS
  quarters +0.056 [−0.155, +0.257] (74%, 42 stars — underpowered), Kepler EB
  morphology +0.056 [−0.015, +0.120] (94%, 524 stars — well powered, tight CI
  still crosses zero). On the EB task uniform sampling wins at 20
  (−0.029 [−0.097, +0.027]) and 40 nodes (−0.090 [−0.134, −0.028], 0% win
  rate). The effect is positive but small on Kepler; it is a task-dependent
  finding, not a general property of the selector.
- **C1 as originally stated (≤20 nodes) is not supported**: the 20-node arm
  crosses zero on TESS and synthetic and is *negative* on Kepler EBs. The ledger
  keeps the original wording and records which arms passed.

The paper's headline is therefore narrower than first hoped:

> At 10 events per curve (about 0.5% of the samples of a dense light curve),
> turning points beat uniform sampling at equal budget on real TESS light and on
> dense synthetic curves. The advantage does not replicate on Kepler
> eclipsing-binary morphology, where the same protocol gives a tight interval
> that includes zero and a reversal at larger budgets.

Everything else in this ledger is either a supporting measurement (C2, C3, C14),
a boundary condition (C4, C7, C10, C13), or a negative result worth one
paragraph (C5, C6, C11).
