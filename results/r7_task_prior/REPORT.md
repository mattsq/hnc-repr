# R7 T1 and T4: a learned task-covariance prior for frozen few-shot probes

Round 7 brief: project file `plans/round7-briefs.md` (sections T1 and T4). Code: `hnc_repr/task_prior.py`, driver `python -m hnc_repr.experiments.task_prior nets|run|relate|analyze`, tests `tests/test_task_prior.py`. Generated tables: `tables.md`; per-seed raw numbers in `raw/`.

## Answer

**Yes, in the related world, and by a wide margin. No, when the auxiliary tasks are unrelated.**

In R6's centre world (aux and target tasks both on latents u5-u8), a task-covariance prior built from the 6 auxiliary readouts lifts frozen-layer probes from R2 0.09 to 0.39 at 16 labels and from 0.36 to 0.54 at 64 labels. With 24 generated auxiliary tasks it reaches 0.44 / 0.58, which beats every R6 method at every budget up to 128 labels: the frozen bottleneck and adapter (+0.12 to +0.15 at 16 labels, +0.13 at 64), the tuned fine-tuning control at <= 1% source drift (+0.36 at 16, +0.13 at 64), and HNC (+0.34 at 16, +0.16 at 64). It costs one ridge fit per auxiliary task and a small kernel computation; there is no training, no continuation and no change to the anchor.

The gain is almost entirely a stacking effect. The prior's learned part is exactly the inner product of the auxiliary readouts' predictions, so the probe is ridge on the frozen layers plus alpha-weighted auxiliary predictions. Auxiliary predictions alone score within 0.01 of the prior at 16 to 128 labels; the isotropic part only adds about 0.01 at full labels and protects against partly related banks (T4).

T4 shows the gain is narrow. It halves when one of the four target latents is missing from the auxiliary tasks, is +0.04 at 64 labels with two of four, and is gone with none. The selected prior weight tracks relatedness closely (shared alpha 0.97 with full overlap, then 0.61, 0.36, 0.25 and 0.01 as overlap drops), so it is a cheap relatedness diagnostic. A harmful prior is mostly caught by the selection: with the choice shared across the target tasks or chosen by marginal likelihood, unrelated or pure-noise banks cost at most 0.05 and usually under 0.01. With a separate choice per target task at 16 labels, the selection itself overfits and unrelated banks cost 0.17 to 0.21.

## Setup

- World and anchors: R6 latent-reuse world (`centre`: high nonlinearity, high relatedness; and `lowrel`: aux on u7-u8, targets on u5-u6), d = 16, seeds 0-2 (lowrel 0-1). The anchor is retrained with R6's recipe; all three seeds reproduce R6's source test R2 exactly (0.810, 0.784, 0.855).
- Features: the anchor's frozen intermediate layers (4 GELU layers of 256 plus the 16-dim embedding, 1,040 columns), standardised with input-only statistics.
- Auxiliary banks: the world's 6 aux tasks, and 24 or 96 generated tasks on the same latent set (`reuse_world._task_bank`, fresh RNG). Readouts are ridge fits on the 4,000 aux rows, penalty by LOO per task (aux LOO R2 about 0.62 for all three banks).
- Prior: Sigma_alpha = (1 - alpha) I + alpha Sigma_aux with Sigma_aux the mean outer product of readout coefficients, each part scaled to unit average prior variance. Base coordinates: standardised layers (`prior_*`) or whitened layers (`prior_white_*`, 890 to 960 whitened dims after a 1e-3 eigenvalue floor). Implemented as kernel ridge with K = (1 - alpha) K_base + alpha P P^T / T, which equals the generalised ridge solution (unit test).
- Probe and selection: kernel ridge with an effectively unpenalised intercept; alpha in {0, .25, .5, .65, .8, .9, .95, .98, 1} and the penalty (15 values) chosen from the labelled rows only, three ways: per-task exact LOO (strictest), LOO averaged over the 8 target tasks (one shared choice, as sklearn `RidgeCV` did in R6), and marginal likelihood. Label subsets are R6's (20 resplits per budget, same RNG); test = 5,000 rows.
- Controls, all re-evaluated under the same probe: ridge on the layers (standardised and whitened), on the embedding and on raw columns; PCA + ridge (k in 2..256 by LOO); R6's frozen bottleneck and MLP adapter (16 dims, trained on the 6 aux tasks); a fine-tuning control (augmented Lagrangian at eps = 1% and distillation at lambda 100 and 1000, candidate selected by aux validation readout within 1% relative source drift, kappa 10; distillation won on all seeds); and the prior with the bottleneck's embedding as its learned part.
- Under the shared-choice protocol the re-evaluated controls reproduce R6: ridge on layers 0.09 / 0.25 / 0.36 / 0.45 / 0.61 (R6 0.08 / 0.25 / 0.36 / 0.45 / 0.61), bottleneck 0.29 / 0.40 / 0.44 / 0.47 / 0.50 (R6 0.29 / 0.39 / 0.44 / 0.46 / 0.50).

## T1 results (centre world, 3 seeds)

Target R2 at 16 / 32 / 64 / 128 / all 2,000 pool labels. Shared-choice selection, the protocol R6 used.

| method | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|
| ridge on frozen layers | 0.089 | 0.252 | 0.362 | 0.453 | 0.607 |
| PCA + ridge on layers | 0.064 | 0.261 | 0.390 | 0.475 | 0.599 |
| frozen bottleneck (R6) | 0.285 | 0.396 | 0.442 | 0.467 | 0.501 |
| frozen MLP adapter (R6) | 0.316 | 0.407 | 0.451 | 0.483 | 0.523 |
| fine-tuning control, <= 1% drift | 0.080 | 0.356 | 0.451 | 0.498 | 0.541 |
| HNC, <= 1% drift (R6 table, R6 probe) | 0.093 | 0.327 | 0.417 | 0.463 | 0.511 |
| prior, bottleneck as learned part | 0.288 | 0.407 | 0.466 | 0.512 | 0.614 |
| **prior, 6 aux tasks** | 0.389 | 0.490 | 0.536 | 0.561 | 0.619 |
| **prior, 24 aux tasks** | 0.437 | 0.544 | 0.581 | 0.598 | 0.629 |
| prior, 24 aux tasks, whitened base | 0.447 | 0.546 | 0.581 | 0.599 | 0.630 |
| prior, 96 aux tasks | 0.441 | 0.547 | 0.585 | 0.603 | 0.631 |
| aux predictions alone (24 tasks) | 0.441 | 0.545 | 0.583 | 0.599 | 0.622 |
| oracle prior (target functions as aux, T4) | 0.463 | 0.561 | 0.596 | 0.610 | 0.634 |
| oracle network pretrained on targets (R6 gate) | 0.62 | 0.74 | 0.79 | 0.81 | 0.83 |

Paired over seeds, prior (24 tasks) minus ridge on layers: +0.348 (SE 0.029) at 16 labels, +0.219 (0.016) at 64. Under the strict per-task selection the prior still gives 0.33 / 0.49 / 0.56 / 0.59 / 0.63 (+0.26 and +0.20 over ridge), while low-dimensional controls suffer more from per-task selection at 16 labels (bottleneck 0.11, fine-tuning control -0.25), so the shared protocol is the fairer comparison for them.

Observations:

1. **More auxiliary tasks help up to about 24.** 6 to 24 tasks adds +0.05 at 16 and 64 labels; 24 to 96 adds under 0.005. With 24 tasks on the right latents the prior is within 0.03 of the oracle prior built from the target functions themselves. The remaining gap to the R6 oracle network (0.79 at 64 labels) is what the frozen layers do not make linearly accessible, not something a probe prior can recover: at 2,000 labels, ridge on the layers reaches only 0.61.
2. **The prior is mostly the auxiliary predictions.** At 16 to 128 labels, aux predictions alone match the prior to within 0.01; the selected alpha is 0.85 to 0.97. The isotropic part matters at full labels (0.629 vs 0.622) and, in T4, when the bank is only partly related.
3. **Well-regularised readouts beat the trained bottleneck.** The 6 ridge readouts (6 dims) beat the bottleneck trained on the same 6 tasks (16 dims) at every budget (0.40 vs 0.29 at 16 labels, 0.55 vs 0.47 at 128). The bottleneck is trained with Adam and no early stopping; part of the prior's margin over it is better regularisation of the aux fit, not the prior as such.
4. **Whitening the base is harmless only because alpha is high.** Ridge on whitened layers is near zero below full labels (0.01 at 64 labels), so the whitened base adds nothing; in the low-relatedness world, where alpha must be small, the whitened-base prior collapses (-0.01 at 64 labels vs 0.29 for the standardised base). Use the standardised base.
5. **Selection cost.** Fixed alpha in 0.65 to 0.95 is within 0.02 of the best fixed alpha at every budget. Choosing alpha per task by LOO loses about 0.09 against the best fixed alpha at 16 labels and 0.01 at 64; the shared choice loses almost nothing.

## T4 results: relatedness (centre world targets on u5-u8, 24-task aux banks, 3 seeds)

Aux banks on 4 latents, of which `k` are target latents and the rest source latents u1-u4. Prior minus ridge on layers, shared-choice selection (per-task selection in brackets), and mean selected alpha (shared choice).

| aux bank | @16 | @64 | @128 | full | alpha @64 | aux predictions alone @64 |
|---|---|---|---|---|---|---|
| oracle (target functions) | +0.375 (+0.306) | +0.233 (+0.223) | +0.157 | +0.027 | 0.97 | 0.598 |
| 4 of 4 target latents | +0.335 (+0.220) | +0.215 (+0.203) | +0.142 | +0.021 | 0.97 | 0.578 |
| 3 of 4 | +0.160 (+0.014) | +0.106 (+0.099) | +0.071 | +0.012 | 0.61 | 0.406 |
| 2 of 4 | +0.021 (-0.096) | +0.043 (+0.034) | +0.033 | +0.007 | 0.36 | 0.216 |
| 1 of 4 | -0.041 (-0.165) | +0.019 (+0.013) | +0.018 | +0.005 | 0.25 | 0.088 |
| 0 of 4 (source latents) | -0.007 (-0.210) | -0.001 (-0.013) | -0.001 | +0.002 | 0.01 | -0.022 |
| pure-noise labels | -0.046 (-0.168) | -0.011 (-0.024) | +0.000 | +0.001 | 0.18 | 0.216 |

Ridge on layers for reference: 0.089 / 0.362 / 0.453 / 0.607 (16 / 64 / 128 / full).

R6's `lowrel` world (aux on u7-u8, targets on u5-u6, 2 seeds) agrees with the "0 of 4" row: the prior ties ridge at 64 labels and above (0.290 vs 0.293 at 64) and costs 0.02 to 0.05 at 16 labels under shared selection, -0.10 to -0.25 under per-task selection. There, every aux-trained method fails: bottleneck -0.03, adapter -0.02, fine-tuning control 0.12 at 64 labels, against 0.29 for plain ridge.

Observations:

1. **Gains decay fast with relatedness.** Losing one of four target latents halves the 64-label gain; with two of four it is +0.04. The auxiliary predictions alone degrade much faster (0.58, 0.41, 0.22, 0.09), and the isotropic component is what keeps the partly related priors above ridge.
2. **Selected alpha is a relatedness diagnostic.** It falls monotonically with overlap (0.97, 0.61, 0.36, 0.25, 0.01) and is computed from the few labelled rows only.
3. **Protection against a harmful prior depends on the selection rule.** With the choice shared across the 8 target tasks, or by marginal likelihood (unrelated and noise banks within 0.01 of ridge at every budget), the worst case is a 0.05 loss at 16 labels. Per-task LOO at 16 labels overfits the 9 x 15 selection grid and loses 0.17 to 0.21, although ridge itself is only 0.07 there. Marginal likelihood is the safest rule but gives up most of the 16-label gain when the prior is right (0.17 vs 0.42 shared LOO with full overlap); at 64 labels and above it is within 0.01 of LOO.

## What this means for round 7

- T1 passes the round-7 gate (beats both ridge on the anchor layers and the frozen bottleneck at some budget) in the related world, so T5 (pseudo-task priors) and T6 (real tables) are now justified. T6 is the real test: the R6 world is built so that the aux and target tasks share latents and the anchor layers carry them linearly.
- T2 and T3 should beat the prior, not just the bottleneck. The prior already reaches 0.44 at 16 labels and 0.58 at 64, near the linear ceiling of the frozen layers (0.61 at 2,000 labels). Room above it needs features that make more of the target functions linearly accessible, which is what T2 (episodic) and T3 (residual banks) try to do.
- Because the learned part is P P^T, the prior is cheap to stack on any representation, including T2 and T3 outputs. A prior from pseudo-tasks (T5) only needs predictions of the pseudo-tasks on the probe rows.

## Cost

Anchor pretraining about 85 s per world and seed. Aux readouts a few seconds. The whole probe grid (23 methods x 3 selection modes x 4 budgets x 20 resplits plus the full pool) took about 8 min per seed on one core, dominated by the 2,000-label full-pool fits; the fine-tuning control took about 30 s. Pitfall: building every candidate's test kernel (5,000 x 2,000) at once OOM-killed runs; the evaluator now builds test kernels only for selected candidates and frees grams after their last use.
