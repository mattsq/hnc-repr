# R7 T6: the task-covariance prior on real tables

**Question.** T1 found that a probe prior built from auxiliary readouts helps a lot in the R6 synthetic world, but it reduces to ridge on the features plus the stacked auxiliary predictions, and it needs auxiliary tasks related to the target. Does it help on real tables, where raw columns have beaten every learned representation so far?

**Answer.** It depends on the table, and the gain comes from the auxiliary labels, not from the prior's form.

- **When it helps.** The held-out columns must be related to the target and also predictable from the remaining inputs, in a way that a linear readout of those inputs cannot already find. Then auxiliary predictions beat every label-free baseline, raw columns included, at 16 to 128 labels:
  - california-housing: +0.12 to +0.22 R2 over the best baseline;
  - adult: +0.02 to +0.06 AUC;
  - diamonds: about +0.05 R2 at 64 to 128 labels, on a target that is close to unpredictable without the held-out size columns.
- **When it does nothing.** On abalone, the held-out weights are about 93% linearly predictable from whole weight. The auxiliary predictions add nothing, and they cost up to 0.08 to 0.16 R2 at 16 labels when the prior weight is chosen by leave-one-out.
- **Prior versus stacking.** The prior is never reliably better than plain stacking. It ties at 64 labels or more, ties or loses at 16 on california, abalone and diamonds, and wins only on adult by 0.01 to 0.04 AUC.
- **Auxiliary predictions alone.** At 16 labels, the auxiliary predictions with no raw columns at all are often the best probe: california 0.32 versus 0.11 for the best baseline (medians), and adult 0.84 versus 0.78 AUC.
- **Is the anchor needed?** Mostly not. On california, gradient boosting on the raw columns is a better auxiliary predictor than the VIME anchor's 1024 layer features (0.50 versus 0.41 R2 at 64 labels, medians). On adult and diamonds the anchor readouts tie or win, but only narrowly.

So the T1 finding transfers in the limited sense that supervised transfer from related, heavily labelled columns helps few-label probes on real tables. The learned prior is a convenient way to write that transfer down. It adds nothing over stacking the auxiliary predictions, and it does not rescue the SSL anchor. The anchor is useful here mainly on california, where holding out median income leaves location columns that a linear probe cannot use.

## Setup

Code: `hnc_repr/experiments/task_prior_tables.py` (driver), using `hnc_repr/task_prior.py` from T1 (PR #29). Tests: `tests/test_task_prior_tables.py`. Numbers: `tables.md`, `summary.json`, `raw/*.json`.

- **Tables and held-out auxiliary columns.** These were chosen from domain knowledge before any probe was run:

  | table | target | held-out auxiliary columns | inputs left |
  |---|---|---|---|
  | abalone | rings | shucked, viscera, shell weight | sex, length, diameter, height, whole weight |
  | california-housing | log median house value | median income, housing median age, total rooms | longitude, latitude, total bedrooms, population, households, ocean proximity |
  | diamonds | log price | carat, x, y, z | cut, colour, clarity, depth, table |
  | adult | income > 50k | age, hours per week, capital gain, capital loss | education, education number, work class, marital status, occupation, relationship, race, sex, country |

- **Splits.** These are the frozen manifest splits for seeds 0, 1 and 2.
  - The anchor is pretrained on the inputs of partition 0. It is the K3 wide VIME encoder: 4 residual blocks of width 256, lr 3e-4, up to 10k steps with the usual SSL early stopping, about 45 to 90 s per anchor.
  - The auxiliary labels are observed on partitions 0 to 2, which is 70% of the rows (2,900 to 4,200).
  - Target label subsets of 16, 32, 64 and 128 rows come from partition 3, with 20 resplits each; the full budget is all of partition 3. Evaluation uses partition 4 (630 to 900 rows).
- **Auxiliary banks.**
  - `cols`: the held-out columns, standardised, with log1p applied to total rooms and capital gain or loss.
  - `gen`: the columns plus their squares, pairwise products and above-median indicators (12 to 18 tasks).
- **Auxiliary predictors.** All are fit on the auxiliary rows only:
  - `lin`: ridge on the raw inputs. Its predictions lie inside the span of the raw columns.
  - `anc`: ridge on the anchor's four taps.
  - `gbm`: histogram gradient boosting on the raw inputs.
- **Probe.** Kernel ridge, as in T1. There is one target, so per-task and shared selection are the same thing. The penalty, plus the prior weight alpha (or the anchor/raw mixing weight, or the number of principal components), is chosen by exact leave-one-out on the labelled rows (`loo`, the main protocol), or by marginal likelihood (`ev`) as a sensitivity check. Adult is fit as a 0/1 regression and scored by AUC.
- **Methods.**
  - Baselines: `raw`, `pca` (raw PCs, k chosen), `anchor` (last tap), `layers` (all taps) and `anchor+raw` (kernel mixture, weight chosen).
  - With auxiliary labels: `aux:<src>:<bank>` (the predictions alone), `stack:<src>:<bank>` (ridge on the raw columns plus the predictions, no prior weight) and `prior:<src>:<bank>` (the T1 prior on the raw base kernel, alpha chosen). There is also `prior:anc:gen@anchor+raw`, whose base kernel is the equal mixture of raw and anchor.
  - Controls: `noise` (the prior built from permuted auxiliary labels) and `oracle` (raw columns plus the true held-out columns at test time).
- **Summaries.** Tables report the mean over seeds of the mean, or the median, over the 20 resplits. At 16 labels the mean is dominated by a few blown-up resplits, so where the two disagree, the medians below are the better guide. "Best baseline" is the best of `raw`, `pca`, `anchor`, `layers` and `anchor+raw` at each budget, picked with hindsight, so it is a deliberately generous bar.

## Results (leave-one-out selection, median over resplits, mean over 3 seeds)

| table | metric | budget | raw | best baseline | aux:anc:cols | stack:anc:cols | prior:anc:cols | prior:gbm:cols | stack:gbm:cols | noise | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| california | R2 | 16 | -0.02 | 0.11 (anchor) | 0.26 | 0.15 | 0.16 | 0.27 | 0.21 | -0.06 | 0.31 |
| | | 64 | 0.28 | 0.37 (layers) | 0.37 | 0.41 | 0.41 | 0.49 | **0.50** | 0.28 | 0.59 |
| | | 128 | 0.33 | 0.43 (anchor) | 0.40 | 0.48 | 0.48 | 0.55 | **0.55** | 0.36 | 0.64 |
| | | full | 0.39 | 0.56 (layers) | 0.41 | 0.53 | 0.53 | 0.59 | 0.59 | 0.44 | 0.68 |
| adult | AUC | 16 | 0.746 | 0.784 (pca) | **0.841** | 0.782 | 0.815 | 0.792 | 0.777 | 0.725 | 0.767 |
| | | 64 | 0.815 | 0.832 (pca) | 0.848 | 0.834 | 0.847 | 0.827 | 0.829 | 0.806 | 0.839 |
| | | 128 | 0.836 | 0.844 (pca) | 0.851 | 0.848 | **0.854** | 0.841 | 0.844 | 0.820 | 0.853 |
| | | full | 0.864 | 0.868 (layers) | 0.855 | 0.868 | 0.870 | 0.864 | 0.867 | 0.859 | 0.890 |
| diamonds | R2 | 16 | -0.05 | -0.05 (raw) | -0.04 | -0.04 | -0.06 | -0.10 | -0.04 | -0.16 | 0.78 |
| | | 64 | -0.01 | -0.00 (layers) | 0.05 | 0.03 | 0.05 | 0.05 | 0.03 | -0.01 | 0.68 |
| | | 128 | 0.02 | 0.02 (layers) | **0.08** | 0.06 | 0.08 | 0.08 | 0.06 | 0.01 | 0.69 |
| | | full | 0.07 | 0.08 (layers) | 0.09 | 0.09 | 0.09 | 0.09 | 0.09 | 0.07 | 0.74 |
| abalone | R2 | 16 | 0.23 | **0.27 (pca)** | 0.21 | 0.22 | 0.14 | 0.20 | 0.18 | 0.21 | 0.24 |
| | | 64 | 0.34 | 0.34 (pca) | 0.31 | 0.33 | 0.33 | 0.32 | 0.33 | 0.32 | 0.43 |
| | | 128 | 0.36 | 0.37 (layers) | 0.33 | 0.36 | 0.36 | 0.36 | 0.36 | 0.35 | 0.47 |
| | | full | 0.38 | 0.39 (layers) | 0.35 | 0.38 | 0.38 | 0.37 | 0.38 | 0.39 | 0.50 |

Per seed, where the prior uses the anchor-readout `cols` bank (prior:anc:cols), minus the best baseline, in medians at 16 / 64 / 128 labels:

- california: seed 0 is +0.10 / +0.12 / +0.09, seed 1 is -0.07 / -0.02 / +0.03, and seed 2 is +0.13 / +0.02 / +0.03.
- With gradient-boosted aux predictions (prior:gbm:cols), california is positive at every budget and seed, from +0.06 to +0.23.
- adult: +0.02 to +0.04 at 16 labels for all seeds, and -0.01 to +0.03 at 64 to 128.
- diamonds: +0.02 to +0.06 at 64 to 128 labels for all seeds, and slightly negative at 16.
- abalone: negative at every budget and seed.

### What the controls say

- **Noise control.** A prior built from permuted labels never helps. With LOO selection it costs up to 0.04 at 16 labels in medians, and far more in means (california -0.69 R2), because one target and a 9 x 15 grid let LOO overfit the choice. Marginal-likelihood selection shrinks that loss to between -0.04 and +0.01 in means. It also cuts the 16-label losses of the useful priors (`ev` tables in `tables.md`), as T1 found.
- **Oracle.** It shows how much the auxiliary columns could carry if they were observed. Abalone has a lot of headroom (+0.11 at 128) that is not predictable from the inputs. The auxiliary readouts get 0.93 LOO R2 from the inputs, but almost all of it is the linear whole-weight signal that raw ridge already uses. Diamonds has a huge oracle (carat is the price), but carat is only 0.24 predictable from cut, colour, clarity, depth and table, so transfer recovers about 0.05. On adult, the auxiliary predictions beat the oracle below full labels. The predicted age and hours work as a low-dimensional "life stage" summary of the categorical inputs, which is easier to fit from 16 labels than the raw values.
- **PCA and stacking.** PCA of the raw columns is the strongest label-free baseline on adult and abalone at 16 labels. On adult it gets between a third and a half of the auxiliary gain. So part of the adult gain is plain dimension reduction, and the rest is the auxiliary labels picking the right low-dimensional directions. Stacking without a prior weight matches the prior at 64 labels or more everywhere.
- **Anchor versus gradient boosting.** The VIME anchor beats raw only on california, by about +0.08 to +0.17 R2 at 64 labels or more. This is the first table in the project where the anchor clearly beats raw, because holding out income leaves a nonlinear location signal. Even there, gradient-boosted auxiliary predictors from the raw inputs beat both the anchor and the anchor-readout priors.

## Caveats

- There are four tables and one held-out column set per table, chosen by hand. No column set was tuned on probe results, but a different choice would give a different relatedness. The setup also assumes that the auxiliary columns are missing at probe time, which is a design choice and not a property of the data.
- Adult is scored by AUC from a 0/1 ridge fit, not by a tuned logistic probe.
- Diamonds R2 stays near 0 for every method except the oracle, so its gains are small in absolute terms.
- Cost: about 12 min of anchors on 4 cores, and about 2 min of probes on 4 cores for all 12 units.

## Suggested next step

If the round goes on, the useful object is "which heavily labelled related columns to predict, and with what predictor", not the prior's form. Gradient-boosted auxiliary predictors are a strong, cheap baseline that any learned representation should now have to beat. T5 (pseudo-tasks with no external labels) can be tested on california and adult, the two tables where auxiliary labels clearly help. Masked-column prediction is essentially this experiment without held-out columns.
