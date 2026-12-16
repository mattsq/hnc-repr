# Round 4, direction 2: label-free steering objectives

Code: `hnc_repr/labelfree.py` (objectives), `hnc_repr/experiments/labelfree_objectives.py` (K2-world driver), `hnc_repr/experiments/labelfree_report.py` (tables), `hnc_repr/experiments/labelfree_tables.py` (real-table check), tests in `tests/test_labelfree.py`. Generated tables: [`tables.md`](tables.md) and [`tables/tables.md`](tables/tables.md); all numbers: `summary.json` and `tables/summary.json`.

## Question

Every label-free steering objective tried so far (residual, logdet, CKA, masked-column pseudo-tasks) ties a random-direction walk at matched drift, so the objective looked like the weakest link (K2, K3, synthesis "where we stand"). Can a different label-free objective steer continuation towards information the anchor discards? We screen candidates in K2's latent-factor world, where the answer is known: the supervised anchor's 64-dimensional final representation keeps the source factor s1 but discards most of s2, s3, s4 and s2·s3, which its first hidden layer and the raw columns still carry. An objective counts only if it beats a random projected walk at matched drift and an independently trained anchor. An objective that does is then checked on real tables.

## Short answer

**Yes in the synthetic world, for one family: reconstruction objectives.** Steering the final representation to reconstruct the input (cross-fitted ridge R² of the raw columns, of the part of the raw columns the anchor cannot predict, or of the anchor's own first-layer principal components) recovers the discarded factors almost as well as a labelled oracle that steers on s2, s3 and s4 directly. A single member beats a random walk at matched realised drift by +17 to +18 points on the discarded-factor mean at full labels and by +45 to +49 at 64 labels, with the same source agreement (0.977). Three-member banks beat a 3-member random bank by +5 (full) and +40 to +44 (64 labels), and the same-size independent ensemble by +6 and +48 to +53.

**Every novelty or independence objective fails.** Cross-fitted linear novelty and nonlinear (random-feature) novelty lose to random walks; residual novelty again helps only at 64 labels; infomax with an invariance penalty is a weak version of residual; ICA-style non-Gaussianity destroys the discarded factors (−45 points at full labels).

**The reconstruction gain is bounded by free baselines, and it does not transfer to real tables.** In the synthetic world, the anchor plus its raw columns ties or beats every reconstruction bank at 16 and 64 labels (−2 to −7 points at 64), and the anchor plus its own first layer beats every bank at every budget (−7 to −9 at full labels). The banks beat anchor + raw only at full labels, through the s2·s3 interaction. On K3's wide VICReg anchor (synthetic, adult, california-housing; 3 seeds), reconstruction members tie the anchor, a drift-matched random walk, an independent anchor and raw + anchor everywhere (all within about ±1.5 points at full labels). There the anchor already encodes what the raw columns add, except at 64 labels on california-housing, and reconstruction steering does not capture that either.

Verdict: reconstruction is the first label-free objective that clearly beats random directions where the answer is known. Like K2's labelled readout steering, though, it moves information the network already has into the final layer. Concatenating the raw columns or an early layer does as well or better at no cost. We do not recommend a wider real-table sweep with it.

## Setup

**World, anchors, solver.** K2's, unchanged (`latent_factors.make_world`, `TapNet`, `experiments.latent_factors.SOLVER`). Per seed (5 seeds, one generated world each): supervised anchor A (4 GELU layers of 256, linear map to a 64-dimensional representation, linear head to 4 source logits; 3,000 AdamW steps, held-out source accuracy 0.87 to 0.89) and 3 independent A anchors, retrained here because K2's weights are not committed. Preserved function: the 4 source logits on 1,024 steering rows. Solver: relative damping 1e-3, Jacobi CG 50, step 2.0, 6 restoration steps, drift tolerance 5e-2, `accept='drift'`. Walks are 50 steps with checkpoints at 10, 25 and 50. Every step was accepted, and mean CG relative residuals were 0.04 to 0.12.

**Objectives** (`labelfree.make_objective`; all use the steering rows only and no labels except `oracle`):

| name | what it maximises |
|---|---|
| `residual` | K2's in-sample residual novelty against the anchor (baseline from rounds 1 to 3b) |
| `xnov` | cross-fitted linear novelty: 1 − two-fold ridge R² of the member's representation from the anchor's |
| `knov` | as `xnov`, with 256 random Fourier features of the anchor's representation added to the predictors (nonlinear novelty) |
| `recon_raw` | two-fold cross-fitted ridge R² of the 36 standardised raw columns from the representation |
| `recon_resid` | as `recon_raw`, targets residualised on the anchor (and earlier members): the part of the input the anchor discards |
| `recon_tap0` | as `recon_resid`, targets are the top 32 principal components of the anchor's first hidden layer |
| `infomax` | log-determinant of the representation's correlation matrix (conditioned on earlier members) minus a clean-versus-corrupted invariance penalty |
| `ica` | log-cosh negentropy of the whitened representation (FastICA contrast) |
| `oracle` | labelled reference: joint ridge readout of s2, s3 and one-hot s4 (K2's readout steering) |

**Stage 1** (screen): one member per objective, three random-walk members per seed. **Stage 2**: 3-member banks for the three reconstruction objectives and infomax. Later members' targets are residualised on the anchor and the earlier members, except `recon_raw`, whose members all get the same targets. Controls: the 3-member random bank, the anchor plus 3 independent anchors, and two free baselines: anchor + raw columns and anchor + first hidden layer.

**Probes.** On K2's 4,000-row probe pool, 5 paired resplits into halves per seed, budgets 16, 64 and full (2,000). s1, s2, s3 and s2·s3 use clipped tuned ridge (`strong_anchor.tuned_ridge`). s4 uses a one-hot ridge classifier with the same scaling and leave-one-out alpha. This replaces K2's tuned logistic probe, which costs about 60 s per 64-dimensional set here (over 5 hours for the screen). "Recovery" is the mean of s2, s3, s2·s3 (R²) and s4 (accuracy), the four things the anchor discards. Differences are paired per seed, mean ± 95 % t half-width over 5 seeds, in points.

**Matched drift.** Every walk takes steps of the same length, so equal step counts are matched in nominal drift. Realised held-out output MSE at step 50 is 0.26 for random walks and 0.27 to 0.30 for the reconstruction walks (`tables.md`, geometry). The screen also reports each member against the random walk interpolated to the member's own realised drift. Where a member drifted beyond the random walk's last checkpoint, the random score is held at its last value (marked * in `tables.md`). Both comparisons agree.

## Results: synthetic world

### Stage 1: single members (step 50)

Levels (mean over seeds):

| set | recovery l16 | recovery l64 | recovery full | s2 full | s4 l64 | s2·s3 full | s1 l16 |
|---|---|---|---|---|---|---|---|
| anchor | −0.05 | 0.11 | 0.51 | 0.51 | 0.40 | 0.14 | 0.85 |
| random-walk member | −0.07 | 0.14 | 0.58 | 0.63 | 0.54 | 0.21 | 0.85 |
| independent anchor | −0.05 | 0.10 | 0.52 | 0.58 | 0.42 | 0.16 | 0.85 |
| residual | −0.03 | 0.28 | 0.62 | 0.70 | 0.58 | 0.19 | 0.81 |
| infomax | −0.05 | 0.25 | 0.60 | 0.66 | 0.52 | 0.16 | 0.77 |
| ica | −0.06 | 0.04 | 0.10 | 0.02 | 0.26 | 0.00 | 0.83 |
| recon_raw | 0.42 | 0.64 | 0.76 | 0.89 | 0.96 | 0.27 | 0.81 |
| recon_resid | 0.33 | 0.61 | 0.74 | 0.88 | 0.93 | 0.24 | 0.74 |
| recon_tap0 | 0.31 | 0.59 | 0.75 | 0.88 | 0.92 | 0.28 | 0.74 |
| oracle (labelled) | 0.53 | 0.68 | 0.79 | 0.93 | 0.99 | 0.29 | 0.78 |
| raw columns | 0.54 | 0.66 | 0.72 | 0.91 | 0.97 | 0.08 | 0.75 |
| anchor first layer | 0.54 | 0.71 | 0.89 | 0.92 | 0.97 | 0.73 | 0.80 |

Member minus the random walk at matched realised drift (recovery, points):

| member | 16 labels | 64 labels | full |
|---|---|---|---|
| residual | +3.0 ± 4.9 | +13.0 ± 9.1 | +4.9 ± 3.6 |
| xnov | −7.5 ± 18.1 | −8.3 ± 7.9 | −5.9 ± 6.2 |
| knov | +1.8 ± 5.4 | −0.8 ± 1.9 | −1.5 ± 1.5 |
| infomax | +1.8 ± 7.8 | +10.5 ± 5.3 | +1.9 ± 3.2 |
| ica | +0.9 ± 2.5 | −10.3 ± 9.3 | −47.5 ± 2.7 |
| **recon_raw** | **+48.0 ± 10.3** | **+49.3 ± 8.5** | **+18.2 ± 4.1** |
| **recon_resid** | **+38.5 ± 12.8** | **+46.0 ± 8.0** | **+17.1 ± 2.4** |
| **recon_tap0** | **+37.1 ± 10.2** | **+44.6 ± 8.5** | **+17.5 ± 2.7** |
| oracle (labelled) | +59.9 ± 4.2 | +53.3 ± 8.5 | +20.8 ± 3.1 |

Against the random walk at the same step, and against an independent anchor alone, the reconstruction members' gains have the same size (`tables.md`). Against the drift-matched random walk, the reconstruction members reach 82 to 87 % (full) and 84 to 92 % (64 labels) of the oracle's gain. Per factor at full labels, `recon_raw` gains over the random walk +26.9 ± 2.3 (s2), +28.5 ± 3.7 (s3), +11.0 ± 2.8 (s4) and +6.3 ± 12.1 (s2·s3, not significant). The gain is mostly reached by step 10 and saturates by step 25, as K2's readout gain did.

Geometry: the reconstruction members barely move the representation. Final-tap affine R² against the anchor is 0.995 to 0.996 and CKA is 0.993 to 0.995, the same as random walks and the oracle. Held-out source agreement is 0.977, the same as random walks. As in K2's readout steering, the gain lives in a small-variance part of the representation. Residual novelty moves the representation more (affine R² 0.970, novelty 0.11) for much less probe value. One cost: a reconstruction member alone loses s1 accuracy at 16 labels (0.74 to 0.81 against 0.85 for the anchor). Adding the anchor's block restores it (0.79 to 0.81).

ICA is an informative failure. Its members stay 99.8 % affine in the anchor and keep 98 % source agreement, yet lose about 50 points of s2 and s3 R². Making the representation non-Gaussian squashed the low-variance directions that carried those factors, so the tuned ridge (alpha down to 1e-3) can no longer read them.

### Stage 2: banks of three (step 50)

| bank minus control (recovery, points) | 16 labels | 64 labels | full |
|---|---|---|---|
| anchor + recon_raw ×3 − anchor + random ×3 | +52.6 ± 10.7 | +44.2 ± 9.1 | +5.0 ± 1.9 |
| anchor + recon_resid ×3 − anchor + random ×3 | +36.4 ± 11.5 | +41.2 ± 8.5 | +4.9 ± 2.8 |
| anchor + recon_tap0 ×3 − anchor + random ×3 | +32.5 ± 6.0 | +39.6 ± 8.3 | +6.5 ± 2.1 |
| anchor + infomax ×3 − anchor + random ×3 | +8.4 ± 7.3 | +18.8 ± 5.3 | −2.4 ± 1.3 |
| anchor + recon_raw ×3 − anchor + independent ×3 | +54.7 ± 15.5 | +52.6 ± 4.2 | +6.0 ± 3.9 |
| anchor + recon_resid ×3 − anchor + independent ×3 | +38.5 ± 8.4 | +49.6 ± 2.9 | +5.9 ± 3.0 |
| anchor + recon_tap0 ×3 − anchor + independent ×3 | +34.7 ± 6.8 | +48.0 ± 3.4 | +7.5 ± 2.4 |
| anchor + recon_raw ×3 − anchor + recon_raw ×1 | −1.6 ± 7.7 | −0.2 ± 1.0 | +2.0 ± 0.5 |
| anchor + recon_resid ×3 − anchor + recon_resid ×1 | −3.1 ± 6.0 | −0.5 ± 1.0 | +2.5 ± 0.9 |
| anchor + recon_tap0 ×3 − anchor + recon_tap0 ×1 | −4.5 ± 5.5 | −0.2 ± 2.7 | +4.1 ± 1.9 |
| **anchor + recon_raw ×3 − anchor + raw** | −7.4 ± 13.8 | −2.3 ± 1.6 | +4.3 ± 3.5 |
| **anchor + recon_resid ×3 − anchor + raw** | −23.6 ± 10.7 | −5.3 ± 1.6 | +4.2 ± 2.0 |
| **anchor + recon_tap0 ×3 − anchor + raw** | −27.5 ± 9.6 | −6.9 ± 2.8 | +5.8 ± 2.6 |
| **anchor + recon_raw ×3 − anchor + first layer** | −4.5 ± 12.5 | −6.5 ± 2.5 | −8.5 ± 1.4 |
| **anchor + recon_resid ×3 − anchor + first layer** | −20.7 ± 10.8 | −9.5 ± 4.4 | −8.6 ± 1.3 |
| **anchor + recon_tap0 ×3 − anchor + first layer** | −24.5 ± 9.6 | −11.1 ± 4.8 | −7.1 ± 2.0 |

- Banks keep the members' lead over random and independent banks. Extra members add +2 to +4 points at full labels, almost all of it on s2·s3 (+7 to +14), and nothing at 16 or 64 labels. The single member already captures what reconstruction can reach linearly.
- Residualising later members' targets (`recon_resid`, `recon_tap0`) gives about the same bank gain as re-using the same targets (`recon_raw`), so the diversity mechanism does little here. Its later members also drift less (held-out MSE 0.29, 0.24, 0.18 for members 1 to 3), because their targets get smaller.
- Against the free baselines, the reconstruction banks win only at full labels against raw columns. That win comes from s2·s3, the one target that is not linear in the raw columns (+20 to +27 points). The anchor's own first layer beats every bank at every budget.
- The infomax bank is a weaker residual bank: ahead of random at 64 labels, behind it at full labels.

## Results: real tables (K3's wide VICReg anchor)

Setup (`labelfree_tables.py`): K3's VICReg encoder (4 pre-norm residual blocks of width 256, 32-dimensional projector preserved, about 0.6 M parameters; learning rate 1e-3 as K3 selected without labels), retrained per (table, seed). One member per walk, steered on the last tap with K3's stage 2 settings: damping 1e-2, CG 30, `accept='drift'`, tolerance 2 % of the output variance, 20 steps, 512 steering rows. Initial step sizes are 10 for the random walk (as K3), 0.2 for residual (as K3) and 2.0 for the reconstruction walks. A scout at 0.2 left the reconstruction walks at a fifth to a tenth of the random walk's drift, so the run was restarted with 2.0. Realised held-out drift is then 0.05 to 0.07 of the output variance for the reconstruction walks against 0.05 to 0.06 for random walks. Probes: `strong_anchor.Prober` (10 paired resplits, full and 64 labels, last tap), 3 seeds.

| comparison (points) | synthetic full | synthetic 64 | adult full | adult 64 | california full | california 64 |
|---|---|---|---|---|---|---|
| recon_raw − random walk | −4.1 ± 4.6 | −0.2 ± 6.4 | +0.5 ± 0.0 | +0.5 ± 0.5 | −0.4 ± 3.0 | +3.5 ± 13.6 |
| recon_resid − random walk | −0.2 ± 1.2 | +0.2 ± 3.6 | +0.2 ± 0.7 | −0.3 ± 1.3 | −0.6 ± 2.9 | −0.3 ± 7.4 |
| anchor + recon_resid − anchor + independent | +0.4 ± 2.8 | +0.5 ± 1.9 | +0.1 ± 1.1 | −0.0 ± 1.5 | −0.8 ± 0.4 | −2.0 ± 7.7 |
| anchor + recon_resid − raw + anchor | +1.8 ± 2.4 | +0.1 ± 1.2 | −0.0 ± 0.3 | −0.8 ± 1.9 | −0.5 ± 1.4 | −7.6 ± 5.6 |
| raw + anchor − anchor | +0.0 ± 0.4 | +0.5 ± 1.6 | +0.2 ± 0.9 | +0.7 ± 1.5 | +0.7 ± 1.3 | +7.0 ± 4.6 |

Nothing moves. The reason is visible in the last row: on these tables, a good SSL anchor's last layer already holds what the raw columns add, so there is little discarded information for a reconstruction objective to bring back. The exception is california-housing at 64 labels, where raw columns add +7.0 ± 4.6. Reconstruction steering does not recover that: anchor + member trails raw + anchor by −7.6 ± 5.6. Members move little (last-tap affine R² 0.97 to 0.99) within the drift budget.

## Cost

A 50-step K2-world member costs 210 s (reconstruction), 240 s (infomax, ICA) or 300 s (novelty objectives) on one core, against 20 s for an independent anchor and 140 s for a random walk. On the VICReg anchor, a 20-step member costs 85 to 110 s, against 90 to 200 s to pretrain an independent anchor (both measured while other runs shared the CPU).

## Verdict

1. **The objective was indeed the weak link, and it can be fixed in the known-answer world.** Rewarding linear reconstruction of the input (or of the anchor's early layer) from the final representation is a label-free steering signal that recovers 82 to 93 % of what a labelled oracle recovers, and it beats drift-matched random walks and independent ensembles by large margins at every label budget. Novelty, nonlinear novelty, decorrelation and non-Gaussianity do not.
2. **Like labelled readout steering (K2), it moves information rather than creating it.** At low labels it ties concatenating the raw columns, and it never beats concatenating the anchor's own first layer. Its only win over the free baselines is a nonlinear interaction (s2·s3) at full labels.
3. **It does not help on real tables with K3's VICReg anchor**, because that anchor discards little that is linearly available in the raw columns. In the one cell where raw columns add something (california-housing, 64 labels), steering does not capture it.

Recommendation: do not promote reconstruction steering to a 10-table sweep. If label-free steering is pursued further, it needs a setting where the anchor demonstrably discards information that no cheap concatenation recovers, such as raw columns that are only nonlinearly informative or anchors trained on a narrow supervised source task. That condition can be checked before any walk, with the `raw + anchor − anchor` and `first layer + anchor − anchor` probes.

## Caveats

- One generator family (K2's), 5 seeds; the factors are cleanly separable and linear in the raw columns up to noise. That makes `recon_raw` near-ideal here and is why raw columns are such a strong baseline.
- s4 uses a ridge classifier, not K2's tuned logistic probe, so s4 levels are not comparable with K2's numbers (anchor s4 at 64 labels: 0.40 here, 0.27 in K2). Probes use 5 resplits instead of K2's 10.
- "Recovery" averages R² and accuracy. Per-factor numbers are in `tables.md`.
- Matched-drift interpolation uses one random member per seed with four points (anchor, steps 10, 25, 50). Some reconstruction members drift slightly beyond the random walk's step-50 point, where the random score is held flat. The same-step comparison gives the same conclusions.
- The real-table check is small: 3 tables, 3 seeds, one member, 20 steps, last tap only. Intervals at 64 labels are wide (up to ±14 points).
- The first attempt at the ICA screen crashed CG with a non-finite curvature, from gradients through an eigendecomposition. ICA now whitens with a Cholesky factor, and the walk loop stops a member cleanly if a solve fails. No member stopped in the reported runs.

## Notes for the README

- Round 4 label-free objectives (`results/r4_labelfree_objectives/`): in K2's latent-factor world, reconstruction objectives (cross-fitted ridge R² of the raw columns, of their part not predictable from the anchor, or of the anchor's first-layer PCs, from the final representation) are the first label-free steering signals that clearly beat drift-matched random walks (+17 points on the discarded factors at full labels, +45 to +49 at 64 labels) and independent ensembles. They reach 82 to 93 % of a labelled oracle's gain. Novelty (linear, cross-fitted, kernel), infomax and ICA objectives do not.
- The gain is bounded by free baselines: anchor + raw columns ties it at 16 to 64 labels, and anchor + its first layer beats it everywhere. On K3's VICReg anchor (synthetic, adult, california-housing) reconstruction steering ties every control.
