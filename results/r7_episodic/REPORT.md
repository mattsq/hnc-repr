# R7 T2: episodic few-shot pretraining of an adapter on the frozen R6 anchor

Brief: project file `plans/round7-briefs.md`, section T2. Code: `hnc_repr/episodic.py`,
driver `hnc_repr/experiments/episodic_adapter.py`, tests `tests/test_episodic.py`.
Tables: `tables.md` (generated), `summary.json`, per-config raw results in `raw/`.

## Verdict

Training the adapter for few-shot linear accessibility works in the narrow sense the brief
asked: it beats R6's ordinary frozen bottleneck and adapter at every budget (centre world,
d16: +0.07 R2 at 16 labels and +0.06 at 64 for the linear episodic adapter, 3 of 3 seeds), and
at 16 to 32 labels it beats every R6 fine-tuning control and matches joint multitask
pretraining. **But it does not beat the simplest well-regularised control**: the 6-dimensional
view made of ridge predictions of the 6 aux tasks from the anchor layers (`aux_readout`)
is better than every episodic variant at 16 and 32 labels in every world and size (by 0.01
to 0.03 for the best episodic variant at 16 labels) and at every budget in the centre world;
the best variant only ties it at 64 to 128 labels in the low-nonlinearity world. The T1 task
prior (PR #29)
is better still (0.39 with the 6 aux tasks, 0.44 with 24 generated tasks, at 16 labels).

So the episodic gain over the bottleneck is mostly a regularisation fix to the bottleneck
(which is trained by Adam with no early stopping and overfits the aux labels), not a new
kind of representation. In this world, where the targets depend on the same latents as the
aux tasks, the aux readout directions already are the few-shot-accessible subspace, and the
episodic objective is a noisier way of finding them. Training the whole encoder episodically
(the fallback) is no better than the adapter (0.34 at 16 labels) and destroys the source
function (relative drift ~1).

The label-free selection rule fails: the aux validation few-shot score always picks an MLP
adapter, which fits the aux tasks better but transfers worse than the linear one.

## Setting

R6 latent-reuse world (`hnc_repr/reuse_world.py`), anchor = R6 TapNet pretrained on the
6 source tasks (100k rows, 8000 steps). Retrained anchors reproduce R6's reference numbers
exactly (seed 0 anchor, anchor layers, bottleneck and adapter match the R6 raw results to
three decimals), so R6's fine-tuning controls are read from `results/r6_latent_reuse/raw`
(kappa 10, best by aux validation within relative drift 0.03, or with no limit for `auxft`).
Evaluation: R6 protocol, ridge probe with LOO penalty on the 8 target tasks, 16 to 128 labels
from the 2,000-row pool, 20 resplits (the same subsets as R6), 5,000 test rows. Only the
4,000 aux rows and their labels train anything; nothing is selected with target labels.

## Method

Episode: a task (one of the base tasks; `mix`: a random Gaussian combination of them half the
time; `mixnl`: that combination through a random tanh), a support set of k rows (k drawn from
8/16/32/64/128) and 256 query rows from the aux rows. The embedding of all aux rows is
standardised, a closed-form ridge probe with intercept is fitted on the support rows and the
loss is the query 1 - R2. 16 episodes per step, 2000 steps, AdamW lr 3e-3, cosine schedule;
the checkpoint (every 200 steps) with the best aux few-shot score on the aux validation rows
is kept. Adapter = linear map or MLP (256 hidden) from the standardised anchor layers
(4 x 256 + d = 1,040 features) to d dims.

Pitfall found on the way: choosing the inner ridge penalty by leave-one-out during training,
as the evaluation probe does, stalls learning (on an untrained embedding LOO picks the largest
penalty, the probe is ~0 and so is the gradient; episode loss stayed above 1 in a toy where a
fixed penalty reaches 0.2). Training uses a fixed penalty of 10 on standardised features
(3 and 30 tested: little difference); evaluation keeps the LOO probe.

## Results (target R2, mean of 3 seeds)

Centre world (high nonlinearity, high relatedness), d = 16:

| representation | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| anchor layers (1,040 dims) | 0.077 | 0.249 | 0.362 | 0.448 |
| R6 bottleneck (linear, regression on aux) | 0.288 | 0.385 | 0.435 | 0.463 |
| R6 adapter (MLP, regression on aux) | 0.283 | 0.375 | 0.440 | 0.475 |
| **episodic, linear** (`ep_lin_aux`) | 0.363 | 0.448 | 0.494 | 0.520 |
| episodic, linear, nonlinear task mixes | 0.355 | 0.454 | 0.496 | 0.521 |
| episodic, MLP, nonlinear task mixes | 0.344 | 0.420 | 0.484 | 0.515 |
| episodic, selected by aux validation | 0.314 | 0.429 | 0.479 | 0.508 |
| episodic whole encoder (lr 1e-4, no preservation) | 0.343 | 0.444 | 0.491 | 0.516 |
| **aux readout** (6 ridge predictions of aux tasks) | 0.390 | 0.491 | 0.531 | 0.553 |
| T1 task prior, 6 aux tasks (PR #29) | 0.389 | 0.490 | 0.536 | 0.561 |
| T1 task prior, 24 generated tasks (PR #29) | 0.437 | 0.544 | 0.581 | 0.598 |
| R6 best fine-tuning (aux FT, no drift limit) | 0.226 | 0.399 | 0.479 | 0.516 |
| R6 augmented Lagrangian, drift <= 0.03 | 0.173 | 0.377 | 0.468 | 0.509 |
| R6 joint multitask pretraining | 0.308 | 0.430 | 0.495 | 0.530 |
| R6 oracle (trained on the targets) | 0.621 | 0.739 | 0.793 | 0.814 |

(T1 numbers are from the T1 thread on the same label draws; its ridge-on-layers baseline is
0.089 at 16 labels against 0.077 here, so treat T1 comparisons as approximate to ~0.01.)

Best episodic variant (linear) minus the controls, paired over seeds (standard error in brackets):

| config | vs bottleneck @16 | @64 | vs aux readout @16 | @64 |
|---|---|---|---|---|
| centre d16 | +0.074 (0.012) | +0.060 (0.008) | -0.027 (0.010) | -0.037 (0.009) |
| centre d32 | +0.075 (0.019) | +0.066 (0.003) | -0.021 (0.007) | -0.026 (0.002) |
| centre d64 | +0.112 (0.005) | +0.072 (0.007) | -0.020 (0.009) | -0.025 (0.005) |
| low nonlinearity d16 | +0.048 (0.008) | +0.044 (0.005) | -0.007 (0.002) | +0.002 (0.006) |
| low relatedness d16 | all methods near or below 0; anchor layers best (0.34 @64) | | | |

(The linear variant with nonlinear mixes is the best one in d32, d64 and low nonlinearity; the
plain linear one in d16.)

Ablations (centre d16, vs bottleneck at 16 / 64 labels): plain aux tasks with an MLP +0.025 /
+0.033; Gaussian task mixes +0.053 / +0.055; nonlinear mixes +0.056 / +0.049; adding the 6
source tasks to the episodes hurts (-0.040 / +0.023: capacity goes to source latents u1-u4);
a supervised term (weight 0.5) changes nothing; one fixed support size of 16 matches the
mixed sizes at 16 labels (+0.061) while a fixed 128 is worse there (+0.030) and better at 128
labels (+0.064 vs +0.052), so the support size does target the budget, weakly. Whitening the
bottleneck (ZCA) is much worse (0.086 at 16 labels), so the episodic gain is not plain
conditioning.

Low relatedness: aux tasks on u7-u8, targets on u5-u6. Every aux-trained view is useless for
the targets (R2 at or below 0), the episodic ones included; only the unadapted anchor layers
transfer (0.07 / 0.34 at 16 / 64). T4 (T1 thread) studies this axis.

## Cost

Linear episodic adapter: 20 to 35 s on one core (2000 steps); MLP: ~90 s; whole encoder:
~45 s. Anchor pretraining ~70 s. The full grid (5 configs x 3 seeds, 5 to 13 variants each)
took about 50 minutes on 4 cores.

## What this suggests

- Optimising few-shot accessibility directly is a sound objective (it fixes the bottleneck's
  overfitting without tuning), but in this world it cannot exceed the aux readout, because the
  best low-dimensional view for targets that share latents with the aux tasks is the aux
  predictions themselves. A test where it could win needs aux tasks whose useful subspace is
  larger than their number (many generated tasks, as in T1's 24-task prior), or targets that
  are nonlinear in the aux predictions.
- A cheap next step is the episodic objective with T1's generated task family, compared at
  equal task sets with the T1 prior; and a label-free selection rule that holds out aux tasks
  (train on 5, score on the 6th) instead of scoring on the training tasks.
