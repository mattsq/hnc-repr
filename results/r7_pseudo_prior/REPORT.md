# R7 T5: task priors from label-free pseudo-tasks

Round 7 brief: project file `plans/round7-briefs.md` (section T5). Builds on T1 (`hnc_repr/task_prior.py`, PR #29), which is used unchanged. Code: `hnc_repr/pseudo_tasks.py`, driver `python -m hnc_repr.experiments.pseudo_prior run|factors|analyze`, tests `tests/test_pseudo_tasks.py`. Generated tables: `tables.md`; per-seed raw numbers in `raw/`.

## Answer

**No. None of 21 label-free pseudo-task priors beats plain ridge on the frozen layers at any budget.** The label-chosen prior weight falls to about 0.0 to 0.1 from 32 labels on, so every pseudo prior collapses to ridge (within 0.01 at 64 labels and above). At 16 labels they lose 0.01 to 0.05, the cost of choosing alpha from 16 rows. Letting the labelled rows also pick the pseudo-task family (`pseudo_select`) is worse (-0.13 at 16 labels). The frozen bottleneck trained on the 6 real aux tasks (0.29 at 16 labels) and the T1 supervised prior (0.44) stay far ahead.

**The failure is factor discovery, not task choice.** A "ceiling" bank of random tasks on all 8 true latent factors uses no labels and no knowledge of which factors the targets use. It lifts ridge from 0.09 to 0.30 at 16 labels and from 0.36 to 0.55 at 64, which is most of the supervised prior's gain (0.44 / 0.58). So a prior built from "plausible functions of a few underlying factors" would work here, even without knowing which factors matter. What fails is building those functions from what we can observe: functions of input columns, of the anchor's layers or of its embedding are not functions of a few factors in this world, and their readouts spread the prior over almost the whole layer space.

## Setup

- World and anchors: R6 latent-reuse `centre` world, d = 16, seeds 0-2, anchors retrained with R6's recipe (source test R2 0.810 / 0.784 / 0.855, identical to R6 and T1). Features: the anchor's 1,040 frozen layer columns, standardised.
- Probe: T1's evaluator unchanged (kernel ridge; prior weight alpha in {0 ... 1} and penalty chosen from the labelled rows only; R6 label draws, 20 resplits, 5,000 test rows). The main tables use T1's shared-choice LOO (one choice across the 8 target tasks, R6-comparable); per-task LOO and marginal likelihood are in `tables.md`. Re-evaluated ridge and bottleneck reproduce T1 exactly.
- Pseudo-task banks. Readouts are fitted on the inputs of the 4,000 aux rows only, so no aux or target label is used:
  - `src`: the anchor's own 6 source outputs.
  - `xcol24`, `xcol128`: input columns (denoising readouts); `xpc24`: top 24 input principal components.
  - `mask24`, `mask96`: masked-column prediction. For column j, a readout of x_j is fitted on the layers computed with x_j masked, then applied to the unmasked layers.
  - `xfn24/96`, `hfn24/96`, `zfn24`: random small tanh networks (the world's task form) of 4 random directions of the inputs, the layers or the 16-dim embedding.
  - `hclus8`, `hclus32`, `xclus32`: k-means cluster indicators of the layers or inputs.
  - `pooled`: all of the above, kernels averaged.
  - `res_*`: the same predictions with the part linear in the anchor's embedding removed (a label-free bet that a new task needs directions the source tasks did not use).
  - `spectral`: no pseudo-task; prior covariance C^p of the layers, p in {0, 0.5, 1, 2, 4} chosen by LOO.
  - `pseudo_select`: bank and alpha chosen jointly from the labelled rows.
- References: T1 priors from the 6 world aux tasks and from 24 generated aux tasks; the oracle prior (target functions on the aux rows); and the factor ceiling (`factors` stage): 24 or 96 random tasks of all 8 true latents, or of the 4 target latents.

## Results (centre world, 3 seeds, shared-choice selection)

Target R2 at 16 / 32 / 64 / 128 / all 2,000 pool labels. Paired differences over seeds are in `tables.md`.

| method | labels used to build it | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|---|
| ridge on frozen layers | none | 0.089 | 0.252 | 0.362 | 0.453 | 0.607 |
| PCA + ridge | none | 0.064 | 0.261 | 0.390 | 0.475 | 0.599 |
| spectral prior C^p | none | 0.051 | 0.250 | 0.409 | 0.491 | 0.606 |
| best single pseudo-task prior at each budget | none | 0.078 | 0.252 | 0.362 | 0.453 | 0.608 |
| pooled pseudo-task prior | none | 0.078 | 0.247 | 0.357 | 0.451 | 0.607 |
| pseudo bank chosen by LOO | none | -0.039 | 0.192 | 0.342 | 0.443 | 0.608 |
| ridge on layers with embedding directions removed | none | -0.029 | 0.050 | 0.106 | 0.176 | 0.342 |
| frozen bottleneck (R6) | 6 aux tasks | 0.285 | 0.396 | 0.442 | 0.467 | 0.501 |
| T1 prior, 6 aux tasks | 6 aux tasks | 0.389 | 0.490 | 0.536 | 0.561 | 0.619 |
| T1 prior, 24 aux tasks | 24 aux tasks | 0.437 | 0.544 | 0.581 | 0.598 | 0.629 |
| oracle prior | target functions on aux rows | 0.463 | 0.561 | 0.596 | 0.610 | 0.634 |
| **ceiling: 24 random tasks of all 8 true factors** | none (true latents) | 0.265 | 0.457 | 0.530 | 0.566 | 0.621 |
| **ceiling: 96 random tasks of all 8 true factors** | none (true latents) | 0.300 | 0.473 | 0.548 | 0.580 | 0.625 |
| 24 random tasks of the 4 target factors | none (true latents) | 0.434 | 0.545 | 0.580 | 0.597 | 0.628 |

Individual pseudo banks at 16 / 64 labels (all within 0.01 of each other from 64 labels on): src 0.037 / 0.360, xcol128 0.064 / 0.360, mask96 0.070 / 0.358, xfn96 0.067 / 0.360, hfn96 0.068 / 0.361, xclus32 0.075 / 0.360, pooled 0.078 / 0.357, res_pooled 0.072 / 0.361.

Observations:

1. **The selection correctly rejects every pseudo prior.** Mean selected alpha at 64 labels is 0.00 to 0.13 for every pseudo bank, against 0.94 to 0.97 for the supervised and factor banks. At 16 labels it is 0.06 to 0.38; that noise is the 0.01 to 0.05 loss. As in T4, the selected alpha is a usable relatedness diagnostic.
2. **The pseudo-task predictions do contain target information, just not concentrated.** Ridge on the pooled pseudo predictions alone reaches 0.575 at full labels (layers 0.607), but only 0.05 at 16 labels and 0.29 at 64. The pseudo readouts span most of what the layers span, so the prior they define is close to isotropic in the directions that matter. Large banks (`xcol128`, `xfn96`, `mask96`) are more related than small ones (0.43 to 0.49 at full labels against 0.21 to 0.23), but more tasks only make the prior more isotropic.
3. **Masked-column prediction is no better than plain input-column readouts** (mask96 vs xcol128: 0.458 vs 0.491 relatedness at full labels; identical as priors). The anchor's layers predict a masked column almost as well as an unmasked one (readout R2 0.46 masked vs 0.81 unmasked), but that does not single out target-relevant directions.
4. **Removing source-aligned directions is wrong here.** The anchor's 16-dim embedding carries most of the target signal it has (source tasks put weight 0.3 on the target latents): ridge on layers without the embedding directions drops from 0.36 to 0.11 at 64 labels. Residualised pseudo banks are no better than the raw ones.
5. **Spectral priors give a small gain at 64 to 128 labels** (+0.05 at 64 labels, SE 0.013; +0.04 at 128) and lose 0.04 at 16 labels. That is the only label-free method that helps, and it is the PCA effect, not task information.
6. **Knowing the factors is worth about 60% of the supervised gain at 16 labels and 85% at 64.** The all-factor ceiling (96 tasks) adds +0.21 at 16 labels and +0.19 at 64; the target-factor bank adds +0.35 and +0.22. So both pieces matter at 16 labels (which factors and which functions), but at 64 labels most of the gain comes from "smooth functions of a few true factors", which a label-free method could in principle supply.

## What this means for round 7

- T5's question has a clear answer in the R6 world: useful task priors do not come for free from pseudo-tasks built on inputs or on the anchor's own representation. The T1 gain needs auxiliary labels that are functions of the same factors as the targets.
- The factor ceiling identifies the missing piece: a pseudo-task generator whose tasks are functions of a few generative factors. Candidates are representations that disentangle or identify the factors (nonlinear ICA, or a pretrained anchor whose embedding coordinates are already near-factors), from which random smooth functions would be drawn. In this world that is a factor-recovery problem first and a prior problem second; testing it would be a new experiment, not a variant of this one.
- For T6 (real tables), held-out columns as auxiliary tasks are labels that the table already provides, so they are the realistic route; this experiment suggests that synthetic pseudo-tasks are not a substitute for them.
- Not done: T2 episodic training on pseudo-tasks. T2's code was not on a pushed branch when this ran, and with the T1 prior rejecting every pseudo bank, an episodic adapter trained on the same pseudo-tasks has no evident signal to learn from.

## Cost

Pseudo-task construction 3 to 7 minutes per seed on one core (masked-column readouts dominate: one forward pass and one 4,000 x 1,040 ridge fit per masked column). The probe grid takes 10 to 20 minutes per seed, dominated by the full-pool budget, and holds about 10 GB with all 30 views; run one seed at a time with `OMP_NUM_THREADS` set (three unthreaded seeds in parallel stalled on BLAS oversubscription, two at the full budget ran out of memory). The factor ceiling stage takes about 6 minutes per seed.
