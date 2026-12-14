# Claim ledger

Every claim this project makes, its status, its evidence, and what would
falsify it. Status values: **supported** (replicated, outside noise),
**suggestive** (direction consistent but inside noise), **refuted** (tested and
lost), **pending** (queued or not yet tested). Updated 2026-12-15.

| # | Claim | Status | Evidence | Falsifier / next test |
| --- | --- | --- | --- | --- |
| C1 | On dense real light with ≤20 events per band, turning-point selection beats uniform subsampling at the same budget | **suggestive, not supported (knife-edge)** | 100 star-level bootstrap replicates, 82 stars / 154 curves: budget 10 turning−uniform = **+0.164** (95% CI [−0.00005, +0.309], win rate **97%**); budget 20 = +0.095 [−0.105, +0.237], 82%; full curve 0.884. Previous 50-star run: +0.187 [−0.013, +0.335], 96% | Falsifier met by five ten-thousandths at budget 10. Adding stars tightened the CI from −0.013 to −0.00005; one more batch should resolve it |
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
| C12 | Estimators need physical invariance before accuracy counts | **supported** | Multi-scale graph fails time dilation; event features fail decimation; bins pass all | — |
| C13 | JEPA pretraining improves the event transformer at this data scale | **refuted** | loss collapses to 0.000 by epoch 5 without embedding collapse; fine-tune 0.737 vs 0.814 supervised | Anti-collapse (VICReg) + ≥10× unlabeled sequences |
| C14 | Early-time skill grows with observed fraction and is usable at the peak cut | **supported** | 0.396 / 0.519 / 0.577 / 0.756 at 25/50/75/100% of the 150-day window | — |

## The headline claim (C1)

The first run (50 stars) gave +0.187 with a 95% CI of [−0.013, +0.335], win
rate 96%. After expanding the TESS catalogue to **82 stars / 154 curves** the
same bootstrap gives **+0.164**, 95% CI **[−0.00005, +0.309]**, win rate
**97%**: the effect held, the interval tightened from −0.013 to five
ten-thousandths below zero, and the pre-registered falsifier still triggers
nominally. C1 remains **suggestive, not supported** — one more batch of stars
should settle it. Budget 20 is +0.095 [−0.105, +0.237], 82%; budget 40 +0.052.

If a larger sample supports C1, the paper's headline is:

> With at most 20 turning-point nodes per passband, the event graph matches or
> beats uniform sampling of the same curve at equal budget, and beats dense
> 66-bin resampling at full length.

Everything else in this ledger is either a supporting measurement (C2, C3, C14),
a boundary condition (C4, C7, C10, C13), or a negative result worth one
paragraph (C5, C6, C11).
