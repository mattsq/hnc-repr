# R4-1: few-label readout steering on real tables

Round 4, direction 1 (next direction 1 in the synthesis report's "where we stand"). Branch `claude/project-thread-7kobyg`. Code: `hnc_repr/fewlabel.py`, driver `hnc_repr/experiments/fewlabel_steering.py`, tests `tests/test_fewlabel.py`. Generated tables: [tables.md](tables.md); all numbers: [summary.json](summary.json); per-unit data: `raw/` (main run) and `split/` (label-split variant).

## Question

K2 found one strong positive: steering a representation towards a linear readout of a target, by null-space continuation that keeps the source function, lifts that target's probe score sharply (s2 R² 0.52 to 0.93 in a synthetic world). Does the same move work as **cheap, function-preserving few-label adaptation** of a real-table SSL anchor? Given L = 16, 32, 64 or 128 labelled rows, steer K3's wide VIME anchor towards a readout of those labels while keeping its VIME outputs fixed, then probe the steered representation with the same L labels. Compare against the anchor itself, its earlier layers, raw features, an MLP probe, LP-FT fine-tuning (with and without a distillation penalty that keeps the VIME outputs), independent ensembles at matched compute, and a random-direction walk. Report source-function preservation for every model that changes the encoder.

## Short answer

**No.** On 4 real tables, few-label readout steering does not beat the frozen anchor at any label budget, and at 64 and 128 labels it usually loses.

- **The steered member overfits the labelled rows.** The steering objective (a leave-one-out ridge readout of the L labels) rises from 0.2 to 0.76 at the anchor to 0.94 to 0.98 after 10 steps on every table and budget except digits at 16 labels, while the test score does not move or falls. Pooled over tables, the steered member at the pre-registered 10 steps is −0.7, −3.2, −4.3 and −9.9 points against the anchor at 16, 32, 64 and 128 labels, with no table's interval above zero except california-housing at 32 labels (+4.8 ± 2.8) and digits at 16 labels (+2.2 ± 2.1). Abalone collapses (−17 to −34 points at 32 to 128 labels).
- **Choosing the stopping step on held-back labels removes the losses but finds no gain.** Steering on half the labels and picking the step (0 = the anchor) by a readout of the other half gives −0.4, −0.8, −0.6 and −0.4 points pooled against the anchor; it picks the anchor itself in 0 to 100 % of resplits (digits mostly), and its only positive interval is california-housing at 32 labels (+2.6 ± 1.9).
- **Steering is not better than a random walk or an independent anchor.** Against a random-direction walk of larger drift, the steered member is within its intervals everywhere except the losses above; against an independent ensemble of matched compute (one extra anchor), likewise.
- **The anchor's own first layer is often a better readout.** On digits, tap 1 is 9.6 to 1.2 points below the steered member, but on adult and abalone tap 1 or 2 matches or beats tap 4 and the steered member at every budget. A frozen probe on an earlier tap costs nothing.
- **Preservation is real but not unique.** At 10 steps, held-out VIME outputs move by 0.8 to 2.5 % of their variance and the VIME reconstruction loss rises 2 to 5 %. LP-FT without a constraint moves them by 10 to 29 % (reconstruction loss +4 to +24 %). But **LP-FT with a distillation penalty preserves the outputs better than steering (0.06 to 0.56 % of variance) at about an eighth of the cost**, with the same accuracy as plain LP-FT. The hard null-space constraint buys nothing a soft penalty does not.
- **Where steering beats fine-tuning, it is because our LP-FT recipe is weak on regression.** Steering beats LP-FT by +2 to +5 points on california-housing and +8 to +24 on abalone; both are regression tables where untuned LP-FT overfits badly (abalone LP-FT is below 0.25 R² at every budget). On the classification tables, steering and LP-FT tie (within ±1 point except adult at 128 labels, −0.9 ± 0.3). Neither beats the frozen anchor's linear probe in a pooled sense.

This narrows the K2 result: readout steering works when many labelled steering rows define the target direction (K2 used 1,024) and the anchor has discarded the target's information from its last layer. Neither holds here. With 16 to 128 labels, a 600k-parameter walk can fit any labelling of the steering rows without changing the source outputs much, which is exactly the freedom the null space gives it.

## Setup

**Tables, seeds, labels.** adult (classification, accuracy), california-housing (regression, R²), digits (10-class, accuracy), abalone (regression, R²); seeds 0 to 2 (frozen manifest splits); labels L = 16, 32, 64, 128. Per (table, seed, L), 3 paired resplits of the probe pool (probe-train and probe-test partitions pooled, split 50/50); the L labelled rows are a class-covering subset of the train half (two per class when L allows, one per class for digits at 16), and the test half is shared by every method. 144 resplits in total.

**Anchor.** K3's wide VIME encoder (`ssl_anchors.SSLEncoder`: stem, 4 pre-norm residual blocks of width 256, MLP decoder; about 0.6 M parameters), learning rate 3e-4 (K3's label-free choice), up to 10,000 AdamW steps with SSL-validation early stopping, pretrained on the pretraining partition. Three independent anchors per (table, seed) with seeds +101 to +103.

**Steering.** Objective: `fewlabel.loo_ridge_score`, the closed-form leave-one-out ridge R² of the L labels (centred one-hot or standardised target) from the standardised last tap (256 columns) of the labelled rows, penalty 1 × mean kernel diagonal. It is exact for ridge and uses every labelled row (K2's two-fold cross-fit would train on 8 rows at L = 16). Preserved function as K3: the VIME decoder outputs on 512 steering rows and a frozen corrupted copy. Solver as K3 stage 2: `continuation_step` with damping 1e-2, CG 30, step 0.2, drift tolerance 2 % of the output variance, `accept='drift'`, 20 steps, checkpoints at 1, 2, 5, 10 and 20. **The main checkpoint, step 10, was fixed before the run** (K2's gain saturated by step 10). Every step was accepted.

**Label-split variant** (added after the first units showed overfitting). Steer on a class-covering half of the L labels; at steps 0 (anchor), 1, 2, 5, 10, 20, fit a ridge readout on that half and score it on the other half; pick the best step (ties to the earlier one). The chosen member is then probed with all L labels like every other method.

**Baselines on the same labels and test rows.**

- Linear probes (protocol v2: `evaluation.tuned_probe` for classes, `strong_anchor.tuned_ridge(clip=True)` for regression) on raw features, each anchor tap, all taps, raw + anchor, anchor + steered member, raw + steered member.
- MLP probe (`fewlabel.mlp_probe`: one hidden layer of 64, weight decay from {1e-2, 1, 100} by 3-fold CV on the labelled rows) on the last tap and on all taps.
- LP-FT (`fewlabel.finetune`): closed-form ridge head on the frozen last tap, then 100 full-batch AdamW steps (lr 1e-4, weight decay 1e-2) on encoder and head. Scored by the head's own predictions, and by a linear probe of the fine-tuned last tap. The distilled variant adds 10 × the mean squared change of the VIME outputs on the steering rows, divided by their variance. No hyperparameter was tuned: with 16 to 128 labels there are no spare labels to tune on, and the recipe was fixed before the run.
- Independent ensembles: the anchor plus 1, 2 or 3 independent anchors (last taps concatenated). "Matched" picks the size whose pretraining time is closest to the 10-step steered walk's: always 1 (a 10-step walk costs 0.32 to 0.48 of a pretraining run).
- Random walk: 20 steps along random projected directions, starting at step 10 with backtracking against the same tolerance (as in K3), with no labels.

Intervals are 95 % t-intervals over the 3 seeds of the paired per-seed differences (each seed's value is a mean over 3 resplits). Pooled rows are the mean of the four table means with a t-interval across tables. With 3 seeds the intervals are wide; no correction for multiple comparisons.

## Results

### Score levels (mean over seeds and resplits)

| table | L | raw | anchor tap 1 | anchor tap 4 | anchor all taps | MLP probe (tap 4) | independent +1 | random walk | steered, step 2 | **steered, step 10** | steered, label-split | LP-FT | LP-FT + distill |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adult | 16 | 0.776 | 0.767 | 0.748 | 0.759 | 0.747 | 0.748 | 0.751 | 0.742 | 0.744 | 0.748 | 0.741 | 0.723 |
| adult | 32 | 0.765 | 0.782 | 0.762 | 0.768 | 0.749 | 0.761 | 0.762 | 0.766 | 0.772 | 0.763 | 0.771 | 0.757 |
| adult | 64 | 0.791 | 0.800 | 0.782 | 0.793 | 0.775 | 0.788 | 0.784 | 0.784 | 0.787 | 0.790 | 0.786 | 0.780 |
| adult | 128 | 0.805 | 0.817 | 0.815 | 0.818 | 0.778 | 0.813 | 0.813 | 0.795 | 0.785 | 0.803 | 0.793 | 0.792 |
| california-housing | 16 | 0.459 | 0.460 | 0.438 | 0.464 | 0.387 | 0.439 | 0.424 | 0.451 | 0.432 | 0.440 | 0.414 | 0.392 |
| california-housing | 32 | 0.485 | 0.470 | 0.510 | 0.539 | 0.528 | 0.548 | 0.512 | 0.561 | 0.558 | 0.536 | 0.516 | 0.498 |
| california-housing | 64 | 0.578 | 0.616 | 0.621 | 0.631 | 0.583 | 0.644 | 0.605 | 0.603 | 0.608 | 0.624 | 0.567 | 0.554 |
| california-housing | 128 | 0.639 | 0.687 | 0.700 | 0.697 | 0.619 | 0.722 | 0.692 | 0.675 | 0.667 | 0.696 | 0.620 | 0.617 |
| digits | 16 | 0.574 | 0.657 | 0.731 | 0.712 | 0.750 | 0.737 | 0.730 | 0.746 | 0.753 | 0.731 | 0.760 | 0.752 |
| digits | 32 | 0.752 | 0.810 | 0.858 | 0.837 | 0.863 | 0.865 | 0.856 | 0.861 | 0.851 | 0.855 | 0.860 | 0.862 |
| digits | 64 | 0.837 | 0.872 | 0.898 | 0.893 | 0.900 | 0.907 | 0.896 | 0.902 | 0.902 | 0.901 | 0.903 | 0.901 |
| digits | 128 | 0.900 | 0.927 | 0.932 | 0.935 | 0.932 | 0.938 | 0.933 | 0.934 | 0.939 | 0.931 | 0.940 | 0.937 |
| abalone | 16 | −0.414 | 0.296 | 0.237 | 0.222 | 0.110 | 0.166 | 0.188 | 0.168 | 0.197 | 0.217 | −0.020 | −0.045 |
| abalone | 32 | 0.374 | 0.433 | 0.438 | 0.449 | 0.156 | 0.422 | 0.427 | 0.262 | 0.260 | 0.381 | 0.016 | −0.035 |
| abalone | 64 | 0.480 | 0.489 | 0.497 | 0.505 | 0.394 | 0.476 | 0.500 | 0.401 | 0.327 | 0.458 | 0.218 | 0.230 |
| abalone | 128 | 0.496 | 0.519 | 0.502 | 0.516 | 0.494 | 0.492 | 0.503 | 0.408 | 0.162 | 0.502 | 0.085 | 0.066 |

"independent +1" is the matched-compute ensemble (anchor + one independent anchor). Every method and step is in `tables.md`.

### Steered member minus references, points (pooled: mean of 4 table means ± t-interval across tables; tables whose own interval is above / below zero)

| L | − anchor (tap 4) | − anchor all taps | − MLP probe | − LP-FT | − independent +1 | − random walk |
|---|---|---|---|---|---|---|
| **step 10** | | | | | | |
| 16 | −0.7 ± 4.0 (1↑ 0↓) | −0.8 ± 5.3 (1↑ 0↓) | +3.3 ± 6.7 | +5.8 ± 17.0 | +1.0 ± 2.8 (1↑ 0↓) | +0.8 ± 2.0 |
| 32 | −3.2 ± 15.9 (1↑ 0↓) | −3.8 ± 16.1 | +3.6 ± 7.8 (1↑) | +6.9 ± 18.8 (1↑ 1↓) | −3.8 ± 13.2 | −2.9 ± 15.0 (1↑) |
| 64 | −4.3 ± 13.5 (0↑ 2↓) | −5.0 ± 13.7 (0↑ 2↓) | −0.7 ± 6.5 (1↑) | +3.7 ± 8.2 (1↑) | −4.8 ± 11.0 (0↑ 2↓) | −4.0 ± 14.0 (0↑ 1↓) |
| 128 | −9.9 ± 25.7 (0↑ 2↓) | −10.3 ± 26.7 (0↑ 3↓) | −6.8 ± 28.3 (0↑ 1↓) | +2.9 ± 6.5 (1↑ 1↓) | −10.3 ± 24.4 (0↑ 3↓) | −9.7 ± 26.0 (0↑ 2↓) |
| **label-split** | | | | | | |
| 16 | −0.4 ± 1.7 | −0.5 ± 2.9 | +3.5 ± 9.0 | +6.0 ± 19.1 | | +1.1 ± 2.3 |
| 32 | −0.8 ± 5.5 (1↑ 1↓) | −1.4 ± 5.9 (0↑ 1↓) | +6.0 ± 17.6 (1↑) | +9.2 ± 28.9 | | −0.6 ± 4.6 |
| 64 | −0.6 ± 3.5 | −1.2 ± 3.8 (0↑ 1↓) | +3.0 ± 4.4 (2↑) | +7.5 ± 18.0 (2↑) | | −0.3 ± 4.2 |
| 128 | −0.4 ± 0.9 | −0.8 ± 1.2 (0↑ 1↓) | +2.7 ± 5.6 | +12.4 ± 31.7 (2↑) | | −0.2 ± 1.0 |

Per-table differences, including against each tap, raw and the distilled fine-tune, are in `tables.md` ("Paired differences"). The two positive intervals against the anchor at step 10 are digits at 16 labels (+2.2 ± 2.1; but +0.3 ± 2.0 against the MLP probe and +2.3 ± 3.3 against the random walk) and california-housing at 32 labels (+4.8 ± 2.8; +4.7 ± 3.3 against the random walk, +1.1 ± 5.6 against independent +1).

### Overfitting: the steering objective against the test score

| table | LOO readout of the L labels, anchor → step 10 (L = 16 / 32 / 64 / 128) | test score change at step 10, points |
|---|---|---|
| adult | 0.23→0.97 / 0.22→0.97 / 0.29→0.96 / 0.31→0.94 | −0.4 / +1.0 / +0.6 / −3.1 |
| california-housing | 0.43→0.97 / 0.60→0.98 / 0.67→0.98 / 0.70→0.98 | −0.5 / +4.8 / −1.3 / −3.2 |
| digits | 0.29→0.58 / 0.50→0.89 / 0.66→0.96 / 0.76→0.98 | +2.2 / −0.7 / +0.4 / +0.7 |
| abalone | 0.41→0.96 / 0.49→0.96 / 0.51→0.96 / 0.49→0.94 | −4.0 / −17.8 / −17.0 / −34.0 |

The walk drives the in-sample leave-one-out readout to near 1 within 5 to 10 steps while moving the last tap very little (affine R² against the anchor 0.97 to 0.99 at step 10): the labelled rows are separated along low-variance directions that do not generalise. Leave-one-out is honest for a fixed representation but not for one optimised on the same rows. Steering with half the labels and probing with all of them (the label-split variant's fixed step 10, `steer_half10` in `tables.md`) is less damaging on abalone (0.42 against 0.16 at 128 labels) but still no better than the anchor.

### Label-split early stopping: share of resplits choosing each step

| table | L = 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| adult | anchor 44 % | 11 % | 11 % | 0 % |
| california-housing | 44 % | 56 % | 56 % | 56 % |
| digits | 100 % | 56 % | 67 % | 67 % |
| abalone | 22 % | 22 % | 11 % | 100 % |

The rest of the choices spread over steps 1 to 20 (`tables.md`). With 8 to 64 validation rows the choice is noisy, which is why the variant ties the anchor rather than tracking the best step.

### Source-function preservation (mean over budgets)

| table | steered, step 2 | steered, step 10 | steered, step 20 | random walk | LP-FT | LP-FT + distill |
|---|---|---|---|---|---|---|
| held-out VIME output MSE / variance | | | | | | |
| adult | 0.0041 | 0.025 | 0.036 | 0.058 | 0.288 | 0.0016 |
| california-housing | 0.0016 | 0.0098 | 0.014 | 0.074 | 0.102 | 0.0006 |
| digits | 0.0015 | 0.025 | 0.044 | 0.089 | 0.145 | 0.0056 |
| abalone | 0.0010 | 0.0076 | 0.012 | 0.062 | 0.152 | 0.0013 |
| VIME reconstruction loss on corrupted held-out rows / anchor's | | | | | | |
| adult | 1.006 | 1.034 | 1.049 | 1.102 | 1.236 | 1.002 |
| california-housing | 1.002 | 1.016 | 1.022 | 1.259 | 1.037 | 1.001 |
| digits | 1.002 | 1.052 | 1.091 | 1.122 | 1.226 | 0.993 |
| abalone | 1.005 | 1.036 | 1.058 | 1.890 | 1.134 | 1.009 |

The random walk was meant to match the steered walk's drift; it ends 2 to 8 times further (it starts at step 10 and backtracks only when the tolerance binds), so it is a conservative control. Mask BCE changes by under 1 % for every model except LP-FT on california-housing and abalone (2 to 8 %).

### Cost (seconds on one core, mean over units)

| table | anchor pretraining | independent pretraining | steered walk, 20 steps | LP-FT | LP-FT + distill | MLP probes |
|---|---|---|---|---|---|---|
| adult | 108 | 102 | 65 | 0.5 | 4.2 | 3.3 |
| california-housing | 99 | 98 | 63 | 0.5 | 3.9 | 5.5 |
| digits | 47 | 71 | 48 | 0.5 | 3.1 | 2.9 |
| abalone | 93 | 73 | 67 | 0.5 | 3.8 | 5.4 |

The 10-step walk costs about 30 seconds, a third to a half of one independent pretraining run and about 8 times the distilled LP-FT.

## Caveats

- **Three seeds.** Intervals are wide, and abalone's regression probes are unstable at 16 and 32 labels (raw features give −0.41 R² at 16). Pooled intervals are over only 4 tables.
- **Untuned fine-tuning.** LP-FT's recipe (100 steps, lr 1e-4) was fixed in advance with no spare labels to tune it; it is clearly too aggressive for regression (abalone, california-housing). A tuned or shorter LP-FT would probably close the gap to the frozen probe there, which would only weaken the case for steering. On classification it ties the frozen probe and the steered member.
- **One steering objective and solver.** Other objectives (a larger ridge penalty, steering several taps, a readout plus an unlabelled consistency term) and smaller steps were not tried. The overfitting pattern (in-sample readout near 1 within 5 steps, with affine R² above 0.97) suggests any objective fitted only on the labelled rows will do the same at these budgets.
- **Main checkpoint.** Step 10 was fixed in advance. Earlier checkpoints lose less (step 2 pooled: −1.2, −2.9, −2.7, −3.4 points) but still never win in a pooled sense.

## What this means for the project

- Few-label readout steering, run as K2 ran it, is not a useful adaptation method on these tables: it overfits, and with honest early stopping it ties the frozen anchor. Its preservation advantage over fine-tuning disappears once fine-tuning has a distillation penalty, which is cheaper and preserves the source outputs more tightly.
- The K2 success had two ingredients these tables lack: a target that the anchor's last layer had discarded but its first layer kept (R² 0.52 against 0.92), and enough labelled steering rows that the readout direction is well determined. On the real tables, the anchor's last tap is already as good as its first (except digits, where the last tap is best) so there is little discarded information to recover, and 16 to 128 rows do not pin the direction.
- If label-guided steering is pursued further, the setting to test is **auxiliary labels**: steer towards a readout of a column or task with many labels (for example a held-out feature, or a related task) and measure the few-label probe of the target. That is closer to K2's regime and avoids fitting the evaluation labels.

## Reproduce

```
pip install -e '.[dev]'
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.fewlabel_steering anchors --workers 4   # ~35 min (48 encoders)
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.fewlabel_steering run --workers 4       # ~3 h
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.fewlabel_steering split --workers 4     # ~50 min
python -m hnc_repr.experiments.fewlabel_steering analyze
```

Anchor weights go to `runs/r4_fewlabel_steering/` (git-ignored); the tuned logistic probes dominate the run time (up to 170 s per resplit on digits).
