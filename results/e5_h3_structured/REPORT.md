# E5: H3 structured novelty with masked-column pseudo-tasks

## Question

Does steering HNC continuation towards *structured, task-like* information (joint-ensemble improvement on cross-fitted masked-column prediction) give larger downstream probe gains than generic residual novelty at the same drift tolerance, and does any gain carry over to pseudo-task columns that were never used for steering?

## Verdict

**H3 is not supported in this setting.** At matched drift tolerance the pseudo-task objective does what it is told on the steering columns, but that does not turn into better downstream probes or better held-out pseudo-tasks than residual novelty:

- **Downstream probes.** Pseudo-task minus residual is indistinguishable from zero on breast-cancer at every setting (64 labels and full labels; all 95% intervals contain 0, and the 86-row test split often gives exactly equal accuracy). On synthetic it is never better and is *worse* with full labels at 4 members: -0.016 [-0.024, -0.008] (main, tol 1e-3) and -0.012 [-0.020, -0.004] (stronger steering).
- **Held-out pseudo-task columns (transfer).** Mixed and small. Pseudo-task beats residual only on synthetic at tol 1e-4 (2 members: -0.003 [-0.005, -0.001] normalised MSE). It is slightly worse on breast-cancer at tol 1e-4 with 4 members (+0.0013 [+0.0001, +0.0025]) and on synthetic at tol 1e-3 with 4 members (+0.004 [+0.002, +0.007]; stronger steering +0.006 [+0.004, +0.008]). Elsewhere the intervals contain 0.
- **Steering columns.** On breast-cancer, pseudo-task steering cuts the out-of-sample masked-column loss on its own steering family far more than residual does (-0.026 to -0.052 at tol 1e-3), yet the held-out families barely move. The objective specialises to its steering columns rather than learning transferable structure. On synthetic, residual even matches or beats pseudo-task on the steering family out of sample once 4 members are grown.
- **Against the baselines.** Every HNC bank (any objective) beats the anchor on breast-cancer probes by about +0.013 to +0.015 at 4 members, but the duplicated-anchor control below gets exactly the same gain (0.9442 full labels with 5 copies of the anchor), so on breast-cancer none of the probe gain comes from new information. No HNC bank beats the independent ensemble: on synthetic the independent 4-member ensemble is +0.033 to +0.037 better with full labels, and it is better on held-out pseudo-tasks on both datasets (pseudo-task minus independent: +0.008 to +0.026 normalised MSE). Independent pretraining (300 steps per member, about 2.3 s for 4 members) was also no more expensive than the cheapest HNC bank and cheaper than any steered one here.
- **Duplicated-anchor control (added after a finding from E2).** `probes.probe` scales each block separately and uses a fixed C = 1, so concatenating exact copies of the anchor changes probe accuracy by itself. The comparison of pseudo-task with residual is between banks of the same size, so this artefact cancels there and the H3 verdict does not change. What it changes is any claim of gain over the anchor; see the next section.


## Setup

- Code: `hnc_repr/structured_objectives.py` (objective), `hnc_repr/experiments/h3_pseudotask.py` (driver and summary), `tests/test_structured_objectives.py`. No existing file was edited.
- **Objective.** For each steering column j, column j is withheld from the encoder input (set to 0, the pretraining mean after `preprocess`). Each member encodes the masked rows. A ridge readout with intercept (penalty 1e-2 times the mean per-feature energy) is solved in closed form on one half of the steering rows and scored on the other half, and vice versa (2-fold cross-fitting). The loss is MSE divided by the target variance. The objective is the mean over steering columns of loss(existing members) minus loss(existing members + candidate), so it rewards joint ensemble improvement; existing-member features are fixed. Gradients go through `torch.linalg.solve`.
- **Column families.**
  - synthetic (20 columns): the downstream label is a function of columns 0-3, so 0-3 are never pseudo-task targets; 4-7 are pure noise and also excluded. Steering = 8-13, held out = 14-19 (noisy copies of 0-3).
  - breast-cancer (30 columns = 10 measurement types x mean/se/worst): whole measurement families are held out. Steering = radius, perimeter, smoothness, concavity, symmetry (15 columns). Held out = texture, area, compactness, concave points, fractal dimension (15 columns).
- **Continuation.** Pilot defaults from `tabular.py`: anchor width 64, embedding 16, 300 pretraining steps, 256 steering rows, damping 1e-3, 12 CG steps; first step from the anchor is undirected, as in the pilot. Members are grown sequentially, and the 2-member bank is the first two members of the 4-member bank (one run, two prefixes).
  - main: 10 steps per member, step size 0.1, drift tolerance 1e-4 and 1e-3.
  - strong: 20 steps per member, step size 0.3, tolerance 1e-3 (to check that the null result is not only because the endpoints barely move).
  - cg50: as main at tolerance 1e-3, but with 50 CG steps instead of 12. Experiment E4 found that 12 CG steps leave the projection's CG residual near 1, so this checks the result with a better-solved projection.
- **Objectives compared.** pseudotask, residual (in-sample residual novelty on clean steering rows, as in the pilot), cka, random. Plus the anchor alone, raw features, and an independent ensemble of 2 or 4 separately pretrained encoders (seeds +100..), each concatenated with the anchor.
- **Evaluation.**
  - Downstream: logistic probe from `probes.py` with fixed C = 1 on the concatenated bank; `probe_low` = 64 labels averaged over 5 label draws that contain every class; `probe_full` = all probe-train rows (85 on breast-cancer, 600 on synthetic). Test rows: 86 and 600.
  - Pseudo-task losses: 5-fold cross-fitted ridge, same normalised MSE, on rows never used for pretraining or steering (source hold-out + probe-train + probe-test features, no labels; 228 rows on breast-cancer, 1600 on synthetic). Reported for the held-out family and, out of sample, for the steering family.
  - Drift: teacher MSE (reconstruction + mask logits) on the clean+corrupted source hold-out rows, max over members.
- Seeds 0-9 (10 seeds; each seed changes the split, anchor, corruption draws and, for synthetic, the data). Intervals are paired t intervals across seeds.
- Wall time: about 4 minutes per setting on 4 CPU cores. `python -m hnc_repr.experiments.h3_pseudotask --out results/e5_h3_structured/main --seeds 0 1 2 3 4 5 6 7 8 9 --tolerances 1e-4 1e-3` and `... --out results/e5_h3_structured/strong --tolerances 1e-3 --steps 20 --step-size 0.3`.

## Headline: pseudo-task minus residual (mean [95% CI], 10 seeds)

Probe columns: positive favours pseudo-task. Pseudo-task loss columns: negative favours pseudo-task.

| dataset | setting | members | probe, 64 labels | probe, full | held-out pseudo-task loss | steering pseudo-task loss (out of sample) |
|---|---|---|---|---|---|---|
| synthetic | main, tol 0.0001 | 2 | +0.0001 [-0.0008, +0.0009] | -0.0005 [-0.0025, +0.0015] | -0.0031 [-0.0047, -0.0014] | -0.0045 [-0.0055, -0.0035] |
| synthetic | main, tol 0.0001 | 4 | +0.0001 [-0.0007, +0.0010] | -0.0018 [-0.0041, +0.0004] | -0.0015 [-0.0034, +0.0004] | -0.0023 [-0.0044, -0.0002] |
| synthetic | main, tol 0.001 | 2 | +0.0002 [-0.0013, +0.0017] | -0.0075 [-0.0156, +0.0006] | -0.0005 [-0.0031, +0.0021] | -0.0019 [-0.0049, +0.0011] |
| synthetic | main, tol 0.001 | 4 | -0.0011 [-0.0024, +0.0003] | -0.0157 [-0.0238, -0.0075] | +0.0043 [+0.0015, +0.0072] | +0.0033 [+0.0008, +0.0058] |
| breast-cancer | main, tol 0.0001 | 2 | -0.0009 [-0.0021, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0002 [-0.0006, +0.0010] | -0.0056 [-0.0082, -0.0029] |
| breast-cancer | main, tol 0.0001 | 4 | +0.0002 [-0.0003, +0.0008] | +0.0000 [+0.0000, +0.0000] | +0.0013 [+0.0001, +0.0025] | -0.0088 [-0.0133, -0.0043] |
| breast-cancer | main, tol 0.001 | 2 | +0.0002 [-0.0020, +0.0025] | -0.0012 [-0.0038, +0.0015] | +0.0016 [-0.0005, +0.0037] | -0.0259 [-0.0311, -0.0207] |
| breast-cancer | main, tol 0.001 | 4 | +0.0005 [-0.0006, +0.0015] | +0.0000 [+0.0000, +0.0000] | +0.0028 [-0.0001, +0.0057] | -0.0394 [-0.0461, -0.0328] |
| synthetic | strong, tol 0.001 | 2 | +0.0018 [-0.0003, +0.0039] | -0.0043 [-0.0111, +0.0025] | +0.0010 [-0.0019, +0.0039] | -0.0004 [-0.0032, +0.0025] |
| synthetic | strong, tol 0.001 | 4 | -0.0007 [-0.0029, +0.0015] | -0.0118 [-0.0197, -0.0040] | +0.0057 [+0.0036, +0.0079] | +0.0043 [+0.0012, +0.0074] |
| breast-cancer | strong, tol 0.001 | 2 | +0.0007 [-0.0012, +0.0026] | -0.0012 [-0.0038, +0.0015] | -0.0009 [-0.0033, +0.0014] | -0.0414 [-0.0525, -0.0304] |
| breast-cancer | strong, tol 0.001 | 4 | -0.0002 [-0.0015, +0.0010] | +0.0000 [+0.0000, +0.0000] | -0.0017 [-0.0061, +0.0028] | -0.0523 [-0.0641, -0.0405] |
| synthetic | cg50, tol 0.001 | 2 | +0.0000 [-0.0014, +0.0015] | -0.0032 [-0.0076, +0.0012] | -0.0038 [-0.0055, -0.0020] | -0.0046 [-0.0059, -0.0032] |
| synthetic | cg50, tol 0.001 | 4 | -0.0001 [-0.0014, +0.0012] | -0.0117 [-0.0169, -0.0065] | -0.0000 [-0.0021, +0.0021] | -0.0010 [-0.0031, +0.0011] |
| breast-cancer | cg50, tol 0.001 | 2 | -0.0007 [-0.0021, +0.0007] | -0.0012 [-0.0038, +0.0015] | +0.0008 [-0.0019, +0.0035] | -0.0193 [-0.0237, -0.0149] |
| breast-cancer | cg50, tol 0.001 | 4 | +0.0002 [-0.0012, +0.0017] | +0.0000 [+0.0000, +0.0000] | +0.0031 [+0.0004, +0.0058] | -0.0316 [-0.0385, -0.0247] |

## Duplicated-anchor control

`duplicate/m2` and `duplicate/m4` are the anchor repeated 3 and 5 times, so they match the 2- and 4-member banks in size and block count. Mean over 10 seeds:

| dataset | bank | probe, 64 labels | probe, full | held-out pseudo-task loss |
|---|---|---|---|---|
| breast-cancer | anchor | 0.9277 | 0.9302 | 0.1990 |
| breast-cancer | anchor x5 | 0.9407 | 0.9442 | 0.1985 |
| synthetic | anchor | 0.6816 | 0.7247 | 0.7892 |
| synthetic | anchor x5 | 0.6799 | 0.7285 | 0.7894 |

Bank minus duplicated anchor at 4 members (mean [95% CI]; positive is better for probes, negative is better for the loss):

| dataset | setting | bank | probe, 64 labels | probe, full | held-out pseudo-task loss |
|---|---|---|---|---|---|
| synthetic | main | pseudotask/tol0.0001/m4 | +0.0002 [-0.0007, +0.0012] | +0.0010 [-0.0007, +0.0027] | -0.0090 [-0.0109, -0.0072] |
| synthetic | main | residual/tol0.0001/m4 | +0.0001 [-0.0005, +0.0007] | +0.0028 [+0.0009, +0.0048] | -0.0075 [-0.0088, -0.0062] |
| synthetic | main | cka/tol0.0001/m4 | +0.0002 [-0.0007, +0.0011] | +0.0012 [-0.0002, +0.0025] | -0.0013 [-0.0019, -0.0007] |
| synthetic | main | random/tol0.0001/m4 | +0.0000 [-0.0005, +0.0005] | -0.0003 [-0.0011, +0.0004] | -0.0005 [-0.0006, -0.0004] |
| synthetic | main | pseudotask/tol0.001/m4 | +0.0001 [-0.0010, +0.0012] | +0.0022 [-0.0007, +0.0050] | -0.0119 [-0.0145, -0.0092] |
| synthetic | main | residual/tol0.001/m4 | +0.0012 [-0.0002, +0.0025] | +0.0178 [+0.0095, +0.0261] | -0.0162 [-0.0196, -0.0127] |
| synthetic | main | cka/tol0.001/m4 | +0.0004 [-0.0007, +0.0015] | +0.0007 [-0.0006, +0.0019] | -0.0014 [-0.0020, -0.0008] |
| synthetic | main | random/tol0.001/m4 | +0.0000 [-0.0005, +0.0005] | -0.0003 [-0.0011, +0.0004] | -0.0005 [-0.0006, -0.0004] |
| synthetic | main | independent/m4 | +0.0067 [+0.0021, +0.0113] | +0.0373 [+0.0234, +0.0513] | -0.0201 [-0.0258, -0.0144] |
| breast-cancer | main | pseudotask/tol0.0001/m4 | +0.0002 [-0.0003, +0.0008] | +0.0000 [+0.0000, +0.0000] | -0.0041 [-0.0057, -0.0026] |
| breast-cancer | main | residual/tol0.0001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0054 [-0.0062, -0.0046] |
| breast-cancer | main | cka/tol0.0001/m4 | +0.0000 [-0.0029, +0.0029] | +0.0012 [-0.0015, +0.0038] | -0.0030 [-0.0042, -0.0018] |
| breast-cancer | main | random/tol0.0001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0004 [-0.0005, -0.0003] |
| breast-cancer | main | pseudotask/tol0.001/m4 | +0.0005 [-0.0002, +0.0012] | +0.0012 [-0.0015, +0.0038] | -0.0135 [-0.0155, -0.0115] |
| breast-cancer | main | residual/tol0.001/m4 | +0.0000 [-0.0008, +0.0008] | +0.0012 [-0.0015, +0.0038] | -0.0163 [-0.0192, -0.0134] |
| breast-cancer | main | cka/tol0.001/m4 | -0.0002 [-0.0031, +0.0026] | +0.0012 [-0.0015, +0.0038] | -0.0036 [-0.0048, -0.0023] |
| breast-cancer | main | random/tol0.001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0004 [-0.0005, -0.0003] |
| breast-cancer | main | independent/m4 | +0.0023 [-0.0014, +0.0061] | -0.0012 [-0.0073, +0.0050] | -0.0298 [-0.0326, -0.0270] |
| synthetic | strong | pseudotask/tol0.001/m4 | +0.0002 [-0.0014, +0.0017] | +0.0047 [+0.0008, +0.0086] | -0.0112 [-0.0140, -0.0084] |
| synthetic | strong | residual/tol0.001/m4 | +0.0008 [-0.0006, +0.0023] | +0.0165 [+0.0093, +0.0237] | -0.0169 [-0.0198, -0.0140] |
| synthetic | strong | cka/tol0.001/m4 | +0.0098 [+0.0058, +0.0137] | +0.0043 [+0.0009, +0.0078] | -0.0019 [-0.0026, -0.0011] |
| synthetic | strong | random/tol0.001/m4 | -0.0005 [-0.0020, +0.0010] | +0.0010 [-0.0007, +0.0027] | -0.0044 [-0.0054, -0.0033] |
| breast-cancer | strong | pseudotask/tol0.001/m4 | +0.0007 [-0.0004, +0.0018] | +0.0012 [-0.0015, +0.0038] | -0.0186 [-0.0218, -0.0154] |
| breast-cancer | strong | residual/tol0.001/m4 | +0.0009 [-0.0002, +0.0021] | +0.0012 [-0.0015, +0.0038] | -0.0170 [-0.0188, -0.0152] |
| breast-cancer | strong | cka/tol0.001/m4 | -0.0005 [-0.0033, +0.0023] | -0.0023 [-0.0076, +0.0029] | -0.0035 [-0.0075, +0.0004] |
| breast-cancer | strong | random/tol0.001/m4 | -0.0002 [-0.0008, +0.0003] | +0.0000 [+0.0000, +0.0000] | -0.0050 [-0.0054, -0.0046] |
| synthetic | cg50 | pseudotask/tol0.001/m4 | -0.0005 [-0.0017, +0.0006] | +0.0002 [-0.0023, +0.0026] | -0.0082 [-0.0102, -0.0062] |
| synthetic | cg50 | residual/tol0.001/m4 | -0.0004 [-0.0019, +0.0010] | +0.0118 [+0.0073, +0.0164] | -0.0082 [-0.0093, -0.0070] |
| synthetic | cg50 | cka/tol0.001/m4 | +0.0001 [-0.0009, +0.0011] | +0.0005 [-0.0010, +0.0020] | -0.0006 [-0.0009, -0.0003] |
| synthetic | cg50 | random/tol0.001/m4 | -0.0000 [-0.0004, +0.0004] | +0.0002 [-0.0005, +0.0008] | -0.0001 [-0.0001, -0.0000] |
| breast-cancer | cg50 | pseudotask/tol0.001/m4 | +0.0005 [-0.0006, +0.0015] | +0.0000 [+0.0000, +0.0000] | -0.0089 [-0.0112, -0.0067] |
| breast-cancer | cg50 | residual/tol0.001/m4 | +0.0002 [-0.0012, +0.0017] | +0.0000 [+0.0000, +0.0000] | -0.0121 [-0.0142, -0.0099] |
| breast-cancer | cg50 | cka/tol0.001/m4 | +0.0007 [-0.0022, +0.0036] | +0.0012 [-0.0015, +0.0038] | -0.0020 [-0.0031, -0.0009] |
| breast-cancer | cg50 | random/tol0.001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0002, -0.0001] |

What this changes:

- **Breast-cancer:** all of the HNC banks' probe gain over the anchor comes from duplication. Against the duplicated anchor every objective, and the independent ensemble too, is within ±0.003 at 64 labels and with full labels, and no interval excludes 0. Breast-cancer cannot tell any of these methods apart on probes.
- **Synthetic:** duplication adds only +0.004 with full labels and -0.002 at 64 labels. Against it, the pseudo-task bank adds little (+0.000 to +0.005 with full labels). Residual novelty at tol 1e-3 is the only steered objective with a clear full-label gain over duplication (+0.018 main, +0.017 strong, +0.012 cg50), and the independent ensemble is far ahead (+0.037). At 64 labels nothing steered beats duplication, except cka in the strong setting (+0.010 [+0.006, +0.014]).
- **Held-out pseudo-task losses:** duplication barely moves them (0.1985 vs 0.1990, 0.7894 vs 0.7892), so the pseudo-task-loss improvements reported for the HNC banks are real, if small, and the pseudo-task-versus-residual comparison is unaffected.
- **H3 verdict:** unchanged. The pseudo-task objective is not better than residual novelty on downstream probes or on held-out pseudo-task columns.

## Leakage checks

- No downstream label is passed to the objective, the readout, or the pseudo-task evaluation; the driver only passes feature tensors to `structured_objectives.py`.
- Synthetic columns 0-3 (the label's inputs) are never pseudo-task targets; `pseudo_task_spec` excludes them and `tests/test_structured_objectives.py::test_spec_excludes_synthetic_label_columns` checks it. Columns 8-19 are noisy linear copies of 0-3, so steering on them does push towards linear access to 0-3. That is legitimate structure, not label leakage, and it is the mechanism H3 hopes to exploit; it still did not beat residual novelty on the downstream probe.
- Steering rows, pretraining rows and pseudo-task evaluation rows are disjoint. Probe-test features appear in the unsupervised pseudo-task evaluation only; nothing fitted on them reaches the downstream probe.
- On breast-cancer, steering and held-out families are whole measurement types, so a held-out column is never the mean/se/worst sibling of a steering column. Different measurement types are still strongly correlated (for example radius and area), so "held out" here means held-out columns, not independent information.

## Caveats

- **Drift is matched by tolerance, not by realised drift.** All steps were accepted at roughly the same rate, but realised held-out drift differs: pseudo-task drifted less than residual at tol 1e-3 in the main run (breast-cancer 0.0022 vs 0.0033; synthetic 0.0014 vs 0.0020) and more in the strong run on synthetic (0.0032 vs 0.0020). A drift-matched Pareto comparison (E2's method) would be fairer; the downstream differences are small enough that it is unlikely to flip the verdict on breast-cancer.
- **CG accuracy.** The default 12 CG steps barely solve the soft projection (finding from E4). With 50 CG steps (`cg50`) the verdict is unchanged: pseudo-task minus residual on full-label synthetic probes at 4 members is -0.012 [-0.017, -0.007], held-out pseudo-task loss is 0.000 [-0.002, +0.002] on synthetic and +0.003 [+0.000, +0.006] on breast-cancer. Realised drift is also better matched there (breast-cancer 0.0014 vs 0.0015, synthetic 0.0007 vs 0.0010).
- Breast-cancer probes are saturated (about 0.94) and the 86-row test split quantises accuracy in steps of 0.012, so probe differences there are close to uninformative. Synthetic is the more useful dataset for this question.
- Endpoints stay close to the anchor (relative weight distance about 2% in main). The strong setting roughly doubles movement and drift and gives the same verdict.
- Fixed probe C = 1, no tuning (E1 adds nested tuning). With per-block scaling this makes probe accuracy depend on the number of blocks, which is why the duplicated-anchor control is needed; a tuned C would be the better long-term fix. Pseudo-task ridge penalty fixed at 1e-2 (relative), 2-fold cross-fitting on 256 steering rows; the objective's own variance may limit it. Masking fills the withheld column with 0 rather than a marginal draw (the anchor was trained with marginal-draw corruption).
- Duplicating an existing member changes the ridge solution slightly (less effective shrinkage), so the objective is not exactly zero for a copy. On a trained anchor the effect was about -0.002, which is small next to the observed effects.
- The pseudo-task objective costs between about 0.7 and 2 times residual in wall time (residual rejects more steps, which costs it backtracking), and on these small tables independent pretraining is cheaper than any steered HNC bank.

## Notes for README / follow-ups

- The objective lives in `hnc_repr/structured_objectives.py` (`make_pseudo_task_objective`, `pseudo_task_spec`). It is not wired into `tabular.py`'s CLI because that file is frozen. (Collected into the README, "Running the experiments".)
- Worth trying next: steer on a *rotating* random subset of columns per step (to prevent specialising to the steering family), a larger steering row set, combining pseudo-task with residual novelty, and E2-style drift-matched frontiers.

## Raw files

- `main/raw/<dataset>_seed<k>.json`, `strong/raw/...`: per-seed metrics for every bank, including per-column held-out losses.
- `cg50/raw/...`, `cg50/summary.json`: the 50-CG-step check.
- `main/summary.json`, `strong/summary.json`: means and all paired differences (pseudo-task against residual, cka, random, anchor, independent; every bank against anchor).

## Full tables

### main (step size 0.1, 10 steps per member)

#### breast-cancer (seeds 0-9, n=10)

| bank | probe_low | probe_full | pseudo_heldout | pseudo_steering | held-out drift (max) | accept | wall s |
|---|---|---|---|---|---|---|---|
| raw | 0.9284 | 0.9302 |  |  |  |  |  |
| anchor | 0.9277 | 0.9302 | 0.1990 | 0.2400 | 0 |  |  |
| duplicate/m2 | 0.9351 | 0.9395 | 0.1980 | 0.2386 |  |  |  |
| duplicate/m4 | 0.9407 | 0.9442 | 0.1985 | 0.2392 |  |  |  |
| independent/m2 | 0.9395 | 0.9407 | 0.1789 | 0.2125 |  |  | 1.2 |
| independent/m4 | 0.9430 | 0.9430 | 0.1687 | 0.1991 |  |  | 2.5 |
| pseudotask/tol0.0001/m2 | 0.9349 | 0.9395 | 0.1953 | 0.2286 | 0.00031 | 1 | 3.4 |
| pseudotask/tol0.0001/m4 | 0.9409 | 0.9442 | 0.1944 | 0.2224 | 0.00034 | 1 | 6.7 |
| residual/tol0.0001/m2 | 0.9358 | 0.9395 | 0.1952 | 0.2342 | 0.00029 | 0.86 | 2.7 |
| residual/tol0.0001/m4 | 0.9407 | 0.9442 | 0.1931 | 0.2311 | 0.00032 | 0.89 | 5.2 |
| cka/tol0.0001/m2 | 0.9356 | 0.9395 | 0.1965 | 0.2369 | 0.00036 | 1 | 1.2 |
| cka/tol0.0001/m4 | 0.9407 | 0.9453 | 0.1955 | 0.2361 | 0.00042 | 1 | 2.4 |
| random/tol0.0001/m2 | 0.9351 | 0.9395 | 0.1978 | 0.2385 | 4.1e-05 | 1 | 1.1 |
| random/tol0.0001/m4 | 0.9407 | 0.9442 | 0.1981 | 0.2390 | 4.2e-05 | 1 | 2.2 |
| pseudotask/tol0.001/m2 | 0.9360 | 0.9395 | 0.1895 | 0.2003 | 0.0022 | 1 | 2.1 |
| pseudotask/tol0.001/m4 | 0.9412 | 0.9453 | 0.1850 | 0.1798 | 0.0022 | 1 | 4.5 |
| residual/tol0.001/m2 | 0.9358 | 0.9407 | 0.1878 | 0.2262 | 0.003 | 1 | 1.3 |
| residual/tol0.001/m4 | 0.9407 | 0.9453 | 0.1822 | 0.2192 | 0.0033 | 1 | 2.5 |
| cka/tol0.001/m2 | 0.9356 | 0.9395 | 0.1963 | 0.2366 | 0.0005 | 1 | 1.2 |
| cka/tol0.001/m4 | 0.9405 | 0.9453 | 0.1949 | 0.2354 | 0.00059 | 1 | 2.3 |
| random/tol0.001/m2 | 0.9351 | 0.9395 | 0.1978 | 0.2385 | 4.1e-05 | 1 | 0.98 |
| random/tol0.001/m4 | 0.9407 | 0.9442 | 0.1981 | 0.2390 | 4.2e-05 | 1 | 1.8 |

Paired differences, pseudotask minus reference (negative is better for pseudo-task losses, positive is better for probes):

| comparison | probe_low | probe_full | pseudo_heldout | pseudo_steering |
|---|---|---|---|---|
| pseudotask/tol0.0001/m2 - anchor | +0.0072 [+0.0032, +0.0112] | +0.0093 [-0.0001, +0.0187] | -0.0037 [-0.0060, -0.0014] | -0.0114 [-0.0153, -0.0075] |
| pseudotask/tol0.0001/m2 - cka | -0.0007 [-0.0044, +0.0030] | +0.0000 [-0.0039, +0.0039] | -0.0011 [-0.0023, -0.0000] | -0.0083 [-0.0120, -0.0046] |
| pseudotask/tol0.0001/m2 - independent | -0.0047 [-0.0080, -0.0013] | -0.0012 [-0.0059, +0.0036] | +0.0164 [+0.0138, +0.0190] | +0.0161 [+0.0113, +0.0209] |
| pseudotask/tol0.0001/m2 - random | -0.0002 [-0.0008, +0.0003] | +0.0000 [+0.0000, +0.0000] | -0.0024 [-0.0035, -0.0014] | -0.0098 [-0.0139, -0.0058] |
| pseudotask/tol0.0001/m2 - residual | -0.0009 [-0.0021, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0002 [-0.0006, +0.0010] | -0.0056 [-0.0082, -0.0029] |
| pseudotask/tol0.0001/m4 - anchor | +0.0133 [+0.0068, +0.0197] | +0.0140 [+0.0037, +0.0242] | -0.0046 [-0.0076, -0.0017] | -0.0176 [-0.0235, -0.0118] |
| pseudotask/tol0.0001/m4 - cka | +0.0002 [-0.0026, +0.0031] | -0.0012 [-0.0038, +0.0015] | -0.0011 [-0.0028, +0.0005] | -0.0137 [-0.0198, -0.0077] |
| pseudotask/tol0.0001/m4 - independent | -0.0021 [-0.0060, +0.0019] | +0.0012 [-0.0050, +0.0073] | +0.0257 [+0.0223, +0.0290] | +0.0232 [+0.0163, +0.0301] |
| pseudotask/tol0.0001/m4 - random | +0.0002 [-0.0003, +0.0008] | +0.0000 [+0.0000, +0.0000] | -0.0037 [-0.0054, -0.0021] | -0.0166 [-0.0231, -0.0101] |
| pseudotask/tol0.0001/m4 - residual | +0.0002 [-0.0003, +0.0008] | +0.0000 [+0.0000, +0.0000] | +0.0013 [+0.0001, +0.0025] | -0.0088 [-0.0133, -0.0043] |
| pseudotask/tol0.001/m2 - anchor | +0.0084 [+0.0041, +0.0127] | +0.0093 [-0.0001, +0.0187] | -0.0095 [-0.0117, -0.0073] | -0.0397 [-0.0456, -0.0337] |
| pseudotask/tol0.001/m2 - cka | +0.0005 [-0.0029, +0.0039] | +0.0000 [-0.0039, +0.0039] | -0.0069 [-0.0085, -0.0053] | -0.0363 [-0.0424, -0.0301] |
| pseudotask/tol0.001/m2 - independent | -0.0035 [-0.0064, -0.0005] | -0.0012 [-0.0059, +0.0036] | +0.0105 [+0.0081, +0.0130] | -0.0122 [-0.0171, -0.0073] |
| pseudotask/tol0.001/m2 - random | +0.0009 [+0.0001, +0.0018] | +0.0000 [+0.0000, +0.0000] | -0.0083 [-0.0101, -0.0065] | -0.0381 [-0.0445, -0.0318] |
| pseudotask/tol0.001/m2 - residual | +0.0002 [-0.0020, +0.0025] | -0.0012 [-0.0038, +0.0015] | +0.0016 [-0.0005, +0.0037] | -0.0259 [-0.0311, -0.0207] |
| pseudotask/tol0.001/m4 - anchor | +0.0135 [+0.0071, +0.0198] | +0.0151 [+0.0047, +0.0255] | -0.0140 [-0.0171, -0.0110] | -0.0602 [-0.0695, -0.0509] |
| pseudotask/tol0.001/m4 - cka | +0.0007 [-0.0021, +0.0035] | +0.0000 [+0.0000, +0.0000] | -0.0100 [-0.0122, -0.0078] | -0.0556 [-0.0658, -0.0453] |
| pseudotask/tol0.001/m4 - independent | -0.0019 [-0.0056, +0.0019] | +0.0023 [-0.0042, +0.0089] | +0.0163 [+0.0133, +0.0193] | -0.0193 [-0.0260, -0.0127] |
| pseudotask/tol0.001/m4 - random | +0.0005 [-0.0002, +0.0012] | +0.0012 [-0.0015, +0.0038] | -0.0131 [-0.0151, -0.0111] | -0.0592 [-0.0698, -0.0485] |
| pseudotask/tol0.001/m4 - residual | +0.0005 [-0.0006, +0.0015] | +0.0000 [+0.0000, +0.0000] | +0.0028 [-0.0001, +0.0057] | -0.0394 [-0.0461, -0.0328] |

Every bank minus anchor:

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| duplicate/m2 | +0.0074 [+0.0032, +0.0117] | +0.0093 [-0.0001, +0.0187] | -0.0010 [-0.0032, +0.0011] |
| duplicate/m4 | +0.0130 [+0.0067, +0.0194] | +0.0140 [+0.0037, +0.0242] | -0.0005 [-0.0035, +0.0025] |
| independent/m2 | +0.0119 [+0.0072, +0.0165] | +0.0105 [+0.0032, +0.0177] | -0.0201 [-0.0230, -0.0172] |
| independent/m4 | +0.0153 [+0.0090, +0.0217] | +0.0128 [+0.0036, +0.0219] | -0.0303 [-0.0341, -0.0265] |
| pseudotask/tol0.0001/m2 | +0.0072 [+0.0032, +0.0112] | +0.0093 [-0.0001, +0.0187] | -0.0037 [-0.0060, -0.0014] |
| pseudotask/tol0.0001/m4 | +0.0133 [+0.0068, +0.0197] | +0.0140 [+0.0037, +0.0242] | -0.0046 [-0.0076, -0.0017] |
| residual/tol0.0001/m2 | +0.0081 [+0.0038, +0.0125] | +0.0093 [-0.0001, +0.0187] | -0.0038 [-0.0063, -0.0014] |
| residual/tol0.0001/m4 | +0.0130 [+0.0067, +0.0194] | +0.0140 [+0.0037, +0.0242] | -0.0059 [-0.0090, -0.0028] |
| cka/tol0.0001/m2 | +0.0079 [+0.0023, +0.0135] | +0.0093 [+0.0007, +0.0179] | -0.0025 [-0.0039, -0.0012] |
| cka/tol0.0001/m4 | +0.0130 [+0.0057, +0.0204] | +0.0151 [+0.0047, +0.0255] | -0.0035 [-0.0057, -0.0014] |
| random/tol0.0001/m2 | +0.0074 [+0.0036, +0.0113] | +0.0093 [-0.0001, +0.0187] | -0.0012 [-0.0035, +0.0010] |
| random/tol0.0001/m4 | +0.0130 [+0.0067, +0.0194] | +0.0140 [+0.0037, +0.0242] | -0.0009 [-0.0039, +0.0022] |
| pseudotask/tol0.001/m2 | +0.0084 [+0.0041, +0.0127] | +0.0093 [-0.0001, +0.0187] | -0.0095 [-0.0117, -0.0073] |
| pseudotask/tol0.001/m4 | +0.0135 [+0.0071, +0.0198] | +0.0151 [+0.0047, +0.0255] | -0.0140 [-0.0171, -0.0110] |
| residual/tol0.001/m2 | +0.0081 [+0.0034, +0.0129] | +0.0105 [+0.0005, +0.0204] | -0.0112 [-0.0148, -0.0075] |
| residual/tol0.001/m4 | +0.0130 [+0.0068, +0.0193] | +0.0151 [+0.0047, +0.0255] | -0.0168 [-0.0215, -0.0122] |
| cka/tol0.001/m2 | +0.0079 [+0.0023, +0.0135] | +0.0093 [+0.0007, +0.0179] | -0.0027 [-0.0040, -0.0013] |
| cka/tol0.001/m4 | +0.0128 [+0.0054, +0.0202] | +0.0151 [+0.0047, +0.0255] | -0.0041 [-0.0061, -0.0020] |
| random/tol0.001/m2 | +0.0074 [+0.0036, +0.0113] | +0.0093 [-0.0001, +0.0187] | -0.0012 [-0.0035, +0.0010] |
| random/tol0.001/m4 | +0.0130 [+0.0067, +0.0194] | +0.0140 [+0.0037, +0.0242] | -0.0009 [-0.0039, +0.0022] |

Every bank minus the duplicated anchor of the same size (anchor repeated 3 or 5 times):

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| independent/m2 | +0.0044 [+0.0012, +0.0076] | +0.0012 [-0.0036, +0.0059] | -0.0190 [-0.0212, -0.0168] |
| independent/m4 | +0.0023 [-0.0014, +0.0061] | -0.0012 [-0.0073, +0.0050] | -0.0298 [-0.0326, -0.0270] |
| pseudotask/tol0.0001/m2 | -0.0002 [-0.0008, +0.0003] | +0.0000 [+0.0000, +0.0000] | -0.0027 [-0.0036, -0.0017] |
| pseudotask/tol0.0001/m4 | +0.0002 [-0.0003, +0.0008] | +0.0000 [+0.0000, +0.0000] | -0.0041 [-0.0057, -0.0026] |
| residual/tol0.0001/m2 | +0.0007 [-0.0004, +0.0018] | +0.0000 [+0.0000, +0.0000] | -0.0028 [-0.0034, -0.0022] |
| residual/tol0.0001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0054 [-0.0062, -0.0046] |
| cka/tol0.0001/m2 | +0.0005 [-0.0033, +0.0042] | +0.0000 [-0.0039, +0.0039] | -0.0015 [-0.0024, -0.0006] |
| cka/tol0.0001/m4 | +0.0000 [-0.0029, +0.0029] | +0.0012 [-0.0015, +0.0038] | -0.0030 [-0.0042, -0.0018] |
| random/tol0.0001/m2 | +0.0000 [-0.0008, +0.0008] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0003, -0.0001] |
| random/tol0.0001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0004 [-0.0005, -0.0003] |
| pseudotask/tol0.001/m2 | +0.0009 [+0.0001, +0.0018] | +0.0000 [+0.0000, +0.0000] | -0.0085 [-0.0103, -0.0067] |
| pseudotask/tol0.001/m4 | +0.0005 [-0.0002, +0.0012] | +0.0012 [-0.0015, +0.0038] | -0.0135 [-0.0155, -0.0115] |
| residual/tol0.001/m2 | +0.0007 [-0.0014, +0.0028] | +0.0012 [-0.0015, +0.0038] | -0.0101 [-0.0127, -0.0076] |
| residual/tol0.001/m4 | +0.0000 [-0.0008, +0.0008] | +0.0012 [-0.0015, +0.0038] | -0.0163 [-0.0192, -0.0134] |
| cka/tol0.001/m2 | +0.0005 [-0.0033, +0.0042] | +0.0000 [-0.0039, +0.0039] | -0.0016 [-0.0026, -0.0007] |
| cka/tol0.001/m4 | -0.0002 [-0.0031, +0.0026] | +0.0012 [-0.0015, +0.0038] | -0.0036 [-0.0048, -0.0023] |
| random/tol0.001/m2 | +0.0000 [-0.0008, +0.0008] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0003, -0.0001] |
| random/tol0.001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0004 [-0.0005, -0.0003] |

#### synthetic (seeds 0-9, n=10)

| bank | probe_low | probe_full | pseudo_heldout | pseudo_steering | held-out drift (max) | accept | wall s |
|---|---|---|---|---|---|---|---|
| raw | 0.6908 | 0.7690 |  |  |  |  |  |
| anchor | 0.6816 | 0.7247 | 0.7892 | 0.7898 | 0 |  |  |
| duplicate/m2 | 0.6816 | 0.7277 | 0.7893 | 0.7898 |  |  |  |
| duplicate/m4 | 0.6799 | 0.7285 | 0.7894 | 0.7899 |  |  |  |
| independent/m2 | 0.6858 | 0.7448 | 0.7678 | 0.7715 |  |  | 1.4 |
| independent/m4 | 0.6866 | 0.7658 | 0.7693 | 0.7726 |  |  | 2.8 |
| pseudotask/tol0.0001/m2 | 0.6815 | 0.7282 | 0.7826 | 0.7824 | 0.00027 | 1 | 2.6 |
| pseudotask/tol0.0001/m4 | 0.6802 | 0.7295 | 0.7804 | 0.7801 | 0.0003 | 1 | 5.1 |
| residual/tol0.0001/m2 | 0.6815 | 0.7287 | 0.7856 | 0.7869 | 0.00019 | 0.85 | 3 |
| residual/tol0.0001/m4 | 0.6800 | 0.7313 | 0.7819 | 0.7824 | 0.0002 | 0.91 | 5.3 |
| cka/tol0.0001/m2 | 0.6820 | 0.7283 | 0.7886 | 0.7889 | 0.00023 | 1 | 1.5 |
| cka/tol0.0001/m4 | 0.6801 | 0.7297 | 0.7881 | 0.7885 | 0.00024 | 1 | 2.8 |
| random/tol0.0001/m2 | 0.6812 | 0.7277 | 0.7891 | 0.7897 | 3.6e-05 | 1 | 1.2 |
| random/tol0.0001/m4 | 0.6799 | 0.7282 | 0.7889 | 0.7895 | 3.7e-05 | 1 | 2.6 |
| pseudotask/tol0.001/m2 | 0.6824 | 0.7308 | 0.7786 | 0.7789 | 0.0014 | 1 | 1.8 |
| pseudotask/tol0.001/m4 | 0.6800 | 0.7307 | 0.7776 | 0.7775 | 0.0014 | 1 | 3.8 |
| residual/tol0.001/m2 | 0.6822 | 0.7383 | 0.7791 | 0.7809 | 0.0019 | 1 | 1.5 |
| residual/tol0.001/m4 | 0.6811 | 0.7463 | 0.7732 | 0.7742 | 0.002 | 1 | 3 |
| cka/tol0.001/m2 | 0.6821 | 0.7283 | 0.7885 | 0.7889 | 0.00028 | 1 | 1.5 |
| cka/tol0.001/m4 | 0.6803 | 0.7292 | 0.7880 | 0.7884 | 0.0003 | 1 | 2.9 |
| random/tol0.001/m2 | 0.6812 | 0.7277 | 0.7891 | 0.7897 | 3.6e-05 | 1 | 1.3 |
| random/tol0.001/m4 | 0.6799 | 0.7282 | 0.7889 | 0.7895 | 3.7e-05 | 1 | 3.1 |

Paired differences, pseudotask minus reference (negative is better for pseudo-task losses, positive is better for probes):

| comparison | probe_low | probe_full | pseudo_heldout | pseudo_steering |
|---|---|---|---|---|
| pseudotask/tol0.0001/m2 - anchor | -0.0001 [-0.0050, +0.0048] | +0.0035 [-0.0004, +0.0074] | -0.0067 [-0.0082, -0.0052] | -0.0074 [-0.0083, -0.0064] |
| pseudotask/tol0.0001/m2 - cka | -0.0005 [-0.0030, +0.0020] | -0.0002 [-0.0021, +0.0018] | -0.0060 [-0.0075, -0.0045] | -0.0065 [-0.0077, -0.0053] |
| pseudotask/tol0.0001/m2 - independent | -0.0043 [-0.0088, +0.0002] | -0.0167 [-0.0313, -0.0020] | +0.0147 [+0.0115, +0.0180] | +0.0109 [+0.0068, +0.0150] |
| pseudotask/tol0.0001/m2 - random | +0.0003 [-0.0008, +0.0014] | +0.0005 [-0.0015, +0.0025] | -0.0065 [-0.0080, -0.0050] | -0.0073 [-0.0081, -0.0064] |
| pseudotask/tol0.0001/m2 - residual | +0.0001 [-0.0008, +0.0009] | -0.0005 [-0.0025, +0.0015] | -0.0031 [-0.0047, -0.0014] | -0.0045 [-0.0055, -0.0035] |
| pseudotask/tol0.0001/m4 - anchor | -0.0015 [-0.0073, +0.0044] | +0.0048 [-0.0002, +0.0099] | -0.0088 [-0.0106, -0.0070] | -0.0096 [-0.0108, -0.0085] |
| pseudotask/tol0.0001/m4 - cka | +0.0000 [-0.0010, +0.0011] | -0.0002 [-0.0021, +0.0017] | -0.0077 [-0.0095, -0.0059] | -0.0083 [-0.0100, -0.0067] |
| pseudotask/tol0.0001/m4 - independent | -0.0065 [-0.0116, -0.0014] | -0.0363 [-0.0502, -0.0224] | +0.0111 [+0.0060, +0.0161] | +0.0075 [+0.0037, +0.0114] |
| pseudotask/tol0.0001/m4 - random | +0.0002 [-0.0008, +0.0013] | +0.0013 [-0.0004, +0.0031] | -0.0085 [-0.0103, -0.0067] | -0.0093 [-0.0104, -0.0082] |
| pseudotask/tol0.0001/m4 - residual | +0.0001 [-0.0007, +0.0010] | -0.0018 [-0.0041, +0.0004] | -0.0015 [-0.0034, +0.0004] | -0.0023 [-0.0044, -0.0002] |
| pseudotask/tol0.001/m2 - anchor | +0.0008 [-0.0046, +0.0061] | +0.0062 [+0.0000, +0.0123] | -0.0106 [-0.0128, -0.0084] | -0.0108 [-0.0123, -0.0094] |
| pseudotask/tol0.001/m2 - cka | +0.0003 [-0.0023, +0.0028] | +0.0025 [-0.0012, +0.0062] | -0.0099 [-0.0121, -0.0077] | -0.0099 [-0.0117, -0.0082] |
| pseudotask/tol0.001/m2 - independent | -0.0034 [-0.0080, +0.0011] | -0.0140 [-0.0300, +0.0020] | +0.0108 [+0.0078, +0.0138] | +0.0075 [+0.0031, +0.0118] |
| pseudotask/tol0.001/m2 - random | +0.0012 [-0.0005, +0.0029] | +0.0032 [+0.0001, +0.0062] | -0.0105 [-0.0127, -0.0083] | -0.0107 [-0.0121, -0.0094] |
| pseudotask/tol0.001/m2 - residual | +0.0002 [-0.0013, +0.0017] | -0.0075 [-0.0156, +0.0006] | -0.0005 [-0.0031, +0.0021] | -0.0019 [-0.0049, +0.0011] |
| pseudotask/tol0.001/m4 - anchor | -0.0016 [-0.0078, +0.0046] | +0.0060 [-0.0000, +0.0120] | -0.0117 [-0.0143, -0.0091] | -0.0123 [-0.0138, -0.0108] |
| pseudotask/tol0.001/m4 - cka | -0.0003 [-0.0013, +0.0007] | +0.0015 [-0.0017, +0.0047] | -0.0105 [-0.0131, -0.0079] | -0.0109 [-0.0130, -0.0089] |
| pseudotask/tol0.001/m4 - independent | -0.0066 [-0.0117, -0.0015] | -0.0352 [-0.0494, -0.0209] | +0.0082 [+0.0036, +0.0129] | +0.0049 [+0.0010, +0.0088] |
| pseudotask/tol0.001/m4 - random | +0.0001 [-0.0011, +0.0013] | +0.0025 [-0.0008, +0.0058] | -0.0114 [-0.0139, -0.0088] | -0.0120 [-0.0134, -0.0106] |
| pseudotask/tol0.001/m4 - residual | -0.0011 [-0.0024, +0.0003] | -0.0157 [-0.0238, -0.0075] | +0.0043 [+0.0015, +0.0072] | +0.0033 [+0.0008, +0.0058] |

Every bank minus anchor:

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| duplicate/m2 | -0.0000 [-0.0056, +0.0055] | +0.0030 [-0.0010, +0.0070] | +0.0001 [+0.0000, +0.0002] |
| duplicate/m4 | -0.0017 [-0.0078, +0.0044] | +0.0038 [-0.0004, +0.0081] | +0.0002 [+0.0001, +0.0003] |
| independent/m2 | +0.0042 [-0.0008, +0.0092] | +0.0202 [+0.0072, +0.0331] | -0.0214 [-0.0247, -0.0181] |
| independent/m4 | +0.0050 [-0.0015, +0.0115] | +0.0412 [+0.0272, +0.0552] | -0.0199 [-0.0256, -0.0142] |
| pseudotask/tol0.0001/m2 | -0.0001 [-0.0050, +0.0048] | +0.0035 [-0.0004, +0.0074] | -0.0067 [-0.0082, -0.0052] |
| pseudotask/tol0.0001/m4 | -0.0015 [-0.0073, +0.0044] | +0.0048 [-0.0002, +0.0099] | -0.0088 [-0.0106, -0.0070] |
| residual/tol0.0001/m2 | -0.0002 [-0.0054, +0.0051] | +0.0040 [-0.0012, +0.0092] | -0.0036 [-0.0045, -0.0027] |
| residual/tol0.0001/m4 | -0.0016 [-0.0077, +0.0045] | +0.0067 [+0.0014, +0.0119] | -0.0073 [-0.0086, -0.0060] |
| cka/tol0.0001/m2 | +0.0004 [-0.0043, +0.0051] | +0.0037 [+0.0003, +0.0070] | -0.0006 [-0.0010, -0.0003] |
| cka/tol0.0001/m4 | -0.0015 [-0.0075, +0.0045] | +0.0050 [+0.0006, +0.0094] | -0.0011 [-0.0017, -0.0005] |
| random/tol0.0001/m2 | -0.0004 [-0.0059, +0.0051] | +0.0030 [-0.0011, +0.0071] | -0.0001 [-0.0002, +0.0000] |
| random/tol0.0001/m4 | -0.0017 [-0.0079, +0.0045] | +0.0035 [-0.0008, +0.0078] | -0.0003 [-0.0005, -0.0002] |
| pseudotask/tol0.001/m2 | +0.0008 [-0.0046, +0.0061] | +0.0062 [+0.0000, +0.0123] | -0.0106 [-0.0128, -0.0084] |
| pseudotask/tol0.001/m4 | -0.0016 [-0.0078, +0.0046] | +0.0060 [-0.0000, +0.0120] | -0.0117 [-0.0143, -0.0091] |
| residual/tol0.001/m2 | +0.0006 [-0.0050, +0.0061] | +0.0137 [+0.0076, +0.0198] | -0.0101 [-0.0123, -0.0079] |
| residual/tol0.001/m4 | -0.0005 [-0.0073, +0.0062] | +0.0217 [+0.0144, +0.0289] | -0.0160 [-0.0194, -0.0126] |
| cka/tol0.001/m2 | +0.0005 [-0.0041, +0.0051] | +0.0037 [+0.0005, +0.0068] | -0.0007 [-0.0010, -0.0004] |
| cka/tol0.001/m4 | -0.0013 [-0.0071, +0.0045] | +0.0045 [+0.0004, +0.0086] | -0.0012 [-0.0018, -0.0006] |
| random/tol0.001/m2 | -0.0004 [-0.0059, +0.0051] | +0.0030 [-0.0011, +0.0071] | -0.0001 [-0.0002, +0.0000] |
| random/tol0.001/m4 | -0.0017 [-0.0079, +0.0045] | +0.0035 [-0.0008, +0.0078] | -0.0003 [-0.0005, -0.0002] |

Every bank minus the duplicated anchor of the same size (anchor repeated 3 or 5 times):

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| independent/m2 | +0.0042 [-0.0007, +0.0092] | +0.0172 [+0.0036, +0.0307] | -0.0215 [-0.0249, -0.0181] |
| independent/m4 | +0.0067 [+0.0021, +0.0113] | +0.0373 [+0.0234, +0.0513] | -0.0201 [-0.0258, -0.0144] |
| pseudotask/tol0.0001/m2 | -0.0001 [-0.0012, +0.0010] | +0.0005 [-0.0012, +0.0022] | -0.0068 [-0.0083, -0.0052] |
| pseudotask/tol0.0001/m4 | +0.0002 [-0.0007, +0.0012] | +0.0010 [-0.0007, +0.0027] | -0.0090 [-0.0109, -0.0072] |
| residual/tol0.0001/m2 | -0.0001 [-0.0008, +0.0005] | +0.0010 [-0.0007, +0.0027] | -0.0037 [-0.0046, -0.0028] |
| residual/tol0.0001/m4 | +0.0001 [-0.0005, +0.0007] | +0.0028 [+0.0009, +0.0048] | -0.0075 [-0.0088, -0.0062] |
| cka/tol0.0001/m2 | +0.0004 [-0.0021, +0.0030] | +0.0007 [-0.0008, +0.0022] | -0.0007 [-0.0010, -0.0005] |
| cka/tol0.0001/m4 | +0.0002 [-0.0007, +0.0011] | +0.0012 [-0.0002, +0.0025] | -0.0013 [-0.0019, -0.0007] |
| random/tol0.0001/m2 | -0.0004 [-0.0007, +0.0000] | +0.0000 [-0.0015, +0.0015] | -0.0002 [-0.0003, -0.0001] |
| random/tol0.0001/m4 | +0.0000 [-0.0005, +0.0005] | -0.0003 [-0.0011, +0.0004] | -0.0005 [-0.0006, -0.0004] |
| pseudotask/tol0.001/m2 | +0.0008 [-0.0008, +0.0024] | +0.0032 [-0.0004, +0.0067] | -0.0107 [-0.0129, -0.0085] |
| pseudotask/tol0.001/m4 | +0.0001 [-0.0010, +0.0012] | +0.0022 [-0.0007, +0.0050] | -0.0119 [-0.0145, -0.0092] |
| residual/tol0.001/m2 | +0.0006 [-0.0005, +0.0017] | +0.0107 [+0.0045, +0.0169] | -0.0102 [-0.0124, -0.0080] |
| residual/tol0.001/m4 | +0.0012 [-0.0002, +0.0025] | +0.0178 [+0.0095, +0.0261] | -0.0162 [-0.0196, -0.0127] |
| cka/tol0.001/m2 | +0.0005 [-0.0021, +0.0031] | +0.0007 [-0.0010, +0.0024] | -0.0008 [-0.0011, -0.0005] |
| cka/tol0.001/m4 | +0.0004 [-0.0007, +0.0015] | +0.0007 [-0.0006, +0.0019] | -0.0014 [-0.0020, -0.0008] |
| random/tol0.001/m2 | -0.0004 [-0.0007, +0.0000] | +0.0000 [-0.0015, +0.0015] | -0.0002 [-0.0003, -0.0001] |
| random/tol0.001/m4 | +0.0000 [-0.0005, +0.0005] | -0.0003 [-0.0011, +0.0004] | -0.0005 [-0.0006, -0.0004] |

### strong (step size 0.3, 20 steps per member)

#### breast-cancer (seeds 0-9, n=10)

| bank | probe_low | probe_full | pseudo_heldout | pseudo_steering | held-out drift (max) | accept | wall s |
|---|---|---|---|---|---|---|---|
| raw | 0.9284 | 0.9302 |  |  |  |  |  |
| anchor | 0.9277 | 0.9302 | 0.1990 | 0.2400 | 0 |  |  |
| duplicate/m2 | 0.9351 | 0.9395 | 0.1980 | 0.2386 |  |  |  |
| duplicate/m4 | 0.9407 | 0.9442 | 0.1985 | 0.2392 |  |  |  |
| independent/m2 | 0.9395 | 0.9407 | 0.1789 | 0.2125 |  |  | 1 |
| independent/m4 | 0.9430 | 0.9430 | 0.1687 | 0.1991 |  |  | 2.1 |
| pseudotask/tol0.001/m2 | 0.9363 | 0.9395 | 0.1867 | 0.1852 | 0.004 | 0.99 | 6.3 |
| pseudotask/tol0.001/m4 | 0.9414 | 0.9453 | 0.1799 | 0.1653 | 0.0042 | 0.99 | 12 |
| residual/tol0.001/m2 | 0.9356 | 0.9407 | 0.1876 | 0.2267 | 0.0033 | 0.74 | 6.7 |
| residual/tol0.001/m4 | 0.9416 | 0.9453 | 0.1815 | 0.2177 | 0.004 | 0.85 | 11 |
| cka/tol0.001/m2 | 0.9365 | 0.9372 | 0.1978 | 0.2379 | 0.0041 | 1 | 3.5 |
| cka/tol0.001/m4 | 0.9402 | 0.9419 | 0.1950 | 0.2349 | 0.0043 | 1 | 6.9 |
| random/tol0.001/m2 | 0.9356 | 0.9395 | 0.1957 | 0.2369 | 0.00068 | 1 | 1.6 |
| random/tol0.001/m4 | 0.9405 | 0.9442 | 0.1935 | 0.2340 | 0.0007 | 1 | 3.3 |

Paired differences, pseudotask minus reference (negative is better for pseudo-task losses, positive is better for probes):

| comparison | probe_low | probe_full | pseudo_heldout | pseudo_steering |
|---|---|---|---|---|
| pseudotask/tol0.001/m2 - anchor | +0.0086 [+0.0046, +0.0126] | +0.0093 [-0.0001, +0.0187] | -0.0123 [-0.0148, -0.0098] | -0.0548 [-0.0669, -0.0426] |
| pseudotask/tol0.001/m2 - cka | -0.0002 [-0.0055, +0.0051] | +0.0023 [-0.0042, +0.0089] | -0.0111 [-0.0144, -0.0077] | -0.0527 [-0.0656, -0.0399] |
| pseudotask/tol0.001/m2 - independent | -0.0033 [-0.0061, -0.0004] | -0.0012 [-0.0059, +0.0036] | +0.0077 [+0.0044, +0.0111] | -0.0273 [-0.0352, -0.0194] |
| pseudotask/tol0.001/m2 - random | +0.0007 [-0.0004, +0.0018] | +0.0000 [+0.0000, +0.0000] | -0.0090 [-0.0116, -0.0064] | -0.0517 [-0.0645, -0.0389] |
| pseudotask/tol0.001/m2 - residual | +0.0007 [-0.0012, +0.0026] | -0.0012 [-0.0038, +0.0015] | -0.0009 [-0.0033, +0.0014] | -0.0414 [-0.0525, -0.0304] |
| pseudotask/tol0.001/m4 - anchor | +0.0137 [+0.0072, +0.0203] | +0.0151 [+0.0047, +0.0255] | -0.0191 [-0.0233, -0.0150] | -0.0746 [-0.0891, -0.0602] |
| pseudotask/tol0.001/m4 - cka | +0.0012 [-0.0023, +0.0046] | +0.0035 [-0.0034, +0.0103] | -0.0151 [-0.0200, -0.0102] | -0.0696 [-0.0840, -0.0551] |
| pseudotask/tol0.001/m4 - independent | -0.0016 [-0.0061, +0.0028] | +0.0023 [-0.0042, +0.0089] | +0.0112 [+0.0075, +0.0148] | -0.0338 [-0.0421, -0.0255] |
| pseudotask/tol0.001/m4 - random | +0.0009 [-0.0007, +0.0025] | +0.0012 [-0.0015, +0.0038] | -0.0136 [-0.0169, -0.0104] | -0.0687 [-0.0828, -0.0546] |
| pseudotask/tol0.001/m4 - residual | -0.0002 [-0.0015, +0.0010] | +0.0000 [+0.0000, +0.0000] | -0.0017 [-0.0061, +0.0028] | -0.0523 [-0.0641, -0.0405] |

Every bank minus anchor:

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| duplicate/m2 | +0.0074 [+0.0032, +0.0117] | +0.0093 [-0.0001, +0.0187] | -0.0010 [-0.0032, +0.0011] |
| duplicate/m4 | +0.0130 [+0.0067, +0.0194] | +0.0140 [+0.0037, +0.0242] | -0.0005 [-0.0035, +0.0025] |
| independent/m2 | +0.0119 [+0.0072, +0.0165] | +0.0105 [+0.0032, +0.0177] | -0.0201 [-0.0230, -0.0172] |
| independent/m4 | +0.0153 [+0.0090, +0.0217] | +0.0128 [+0.0036, +0.0219] | -0.0303 [-0.0341, -0.0265] |
| pseudotask/tol0.001/m2 | +0.0086 [+0.0046, +0.0126] | +0.0093 [-0.0001, +0.0187] | -0.0123 [-0.0148, -0.0098] |
| pseudotask/tol0.001/m4 | +0.0137 [+0.0072, +0.0203] | +0.0151 [+0.0047, +0.0255] | -0.0191 [-0.0233, -0.0150] |
| residual/tol0.001/m2 | +0.0079 [+0.0034, +0.0124] | +0.0105 [+0.0022, +0.0187] | -0.0114 [-0.0150, -0.0079] |
| residual/tol0.001/m4 | +0.0140 [+0.0077, +0.0202] | +0.0151 [+0.0047, +0.0255] | -0.0175 [-0.0215, -0.0134] |
| cka/tol0.001/m2 | +0.0088 [+0.0028, +0.0149] | +0.0070 [-0.0011, +0.0150] | -0.0012 [-0.0033, +0.0008] |
| cka/tol0.001/m4 | +0.0126 [+0.0066, +0.0185] | +0.0116 [+0.0038, +0.0195] | -0.0040 [-0.0056, -0.0025] |
| random/tol0.001/m2 | +0.0079 [+0.0041, +0.0117] | +0.0093 [-0.0001, +0.0187] | -0.0033 [-0.0056, -0.0010] |
| random/tol0.001/m4 | +0.0128 [+0.0065, +0.0191] | +0.0140 [+0.0037, +0.0242] | -0.0055 [-0.0087, -0.0024] |

Every bank minus the duplicated anchor of the same size (anchor repeated 3 or 5 times):

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| independent/m2 | +0.0044 [+0.0012, +0.0076] | +0.0012 [-0.0036, +0.0059] | -0.0190 [-0.0212, -0.0168] |
| independent/m4 | +0.0023 [-0.0014, +0.0061] | -0.0012 [-0.0073, +0.0050] | -0.0298 [-0.0326, -0.0270] |
| pseudotask/tol0.001/m2 | +0.0012 [+0.0003, +0.0020] | +0.0000 [+0.0000, +0.0000] | -0.0113 [-0.0138, -0.0088] |
| pseudotask/tol0.001/m4 | +0.0007 [-0.0004, +0.0018] | +0.0012 [-0.0015, +0.0038] | -0.0186 [-0.0218, -0.0154] |
| residual/tol0.001/m2 | +0.0005 [-0.0014, +0.0024] | +0.0012 [-0.0015, +0.0038] | -0.0104 [-0.0124, -0.0083] |
| residual/tol0.001/m4 | +0.0009 [-0.0002, +0.0021] | +0.0012 [-0.0015, +0.0038] | -0.0170 [-0.0188, -0.0152] |
| cka/tol0.001/m2 | +0.0014 [-0.0044, +0.0072] | -0.0023 [-0.0089, +0.0042] | -0.0002 [-0.0040, +0.0036] |
| cka/tol0.001/m4 | -0.0005 [-0.0033, +0.0023] | -0.0023 [-0.0076, +0.0029] | -0.0035 [-0.0075, +0.0004] |
| random/tol0.001/m2 | +0.0005 [-0.0011, +0.0020] | +0.0000 [+0.0000, +0.0000] | -0.0023 [-0.0025, -0.0021] |
| random/tol0.001/m4 | -0.0002 [-0.0008, +0.0003] | +0.0000 [+0.0000, +0.0000] | -0.0050 [-0.0054, -0.0046] |

#### synthetic (seeds 0-9, n=10)

| bank | probe_low | probe_full | pseudo_heldout | pseudo_steering | held-out drift (max) | accept | wall s |
|---|---|---|---|---|---|---|---|
| raw | 0.6908 | 0.7690 |  |  |  |  |  |
| anchor | 0.6816 | 0.7247 | 0.7892 | 0.7898 | 0 |  |  |
| duplicate/m2 | 0.6816 | 0.7277 | 0.7893 | 0.7898 |  |  |  |
| duplicate/m4 | 0.6799 | 0.7285 | 0.7894 | 0.7899 |  |  |  |
| independent/m2 | 0.6858 | 0.7448 | 0.7678 | 0.7715 |  |  | 1.1 |
| independent/m4 | 0.6866 | 0.7658 | 0.7693 | 0.7726 |  |  | 2.2 |
| pseudotask/tol0.001/m2 | 0.6837 | 0.7300 | 0.7801 | 0.7809 | 0.0032 | 1 | 4.3 |
| pseudotask/tol0.001/m4 | 0.6801 | 0.7332 | 0.7782 | 0.7792 | 0.0032 | 1 | 8.3 |
| residual/tol0.001/m2 | 0.6819 | 0.7343 | 0.7791 | 0.7812 | 0.002 | 0.78 | 7 |
| residual/tol0.001/m4 | 0.6808 | 0.7450 | 0.7725 | 0.7749 | 0.0021 | 0.87 | 12 |
| cka/tol0.001/m2 | 0.6843 | 0.7302 | 0.7884 | 0.7884 | 0.0024 | 1 | 3.8 |
| cka/tol0.001/m4 | 0.6897 | 0.7328 | 0.7875 | 0.7874 | 0.0025 | 1 | 8 |
| random/tol0.001/m2 | 0.6812 | 0.7275 | 0.7872 | 0.7879 | 0.00059 | 1 | 2.1 |
| random/tol0.001/m4 | 0.6794 | 0.7295 | 0.7850 | 0.7854 | 0.0006 | 1 | 4.4 |

Paired differences, pseudotask minus reference (negative is better for pseudo-task losses, positive is better for probes):

| comparison | probe_low | probe_full | pseudo_heldout | pseudo_steering |
|---|---|---|---|---|
| pseudotask/tol0.001/m2 - anchor | +0.0020 [-0.0037, +0.0078] | +0.0053 [-0.0007, +0.0114] | -0.0091 [-0.0119, -0.0063] | -0.0089 [-0.0106, -0.0073] |
| pseudotask/tol0.001/m2 - cka | -0.0006 [-0.0072, +0.0060] | -0.0002 [-0.0056, +0.0053] | -0.0082 [-0.0106, -0.0058] | -0.0076 [-0.0097, -0.0054] |
| pseudotask/tol0.001/m2 - independent | -0.0022 [-0.0076, +0.0033] | -0.0148 [-0.0293, -0.0004] | +0.0123 [+0.0091, +0.0154] | +0.0094 [+0.0048, +0.0140] |
| pseudotask/tol0.001/m2 - random | +0.0024 [+0.0012, +0.0037] | +0.0025 [-0.0009, +0.0059] | -0.0071 [-0.0096, -0.0045] | -0.0071 [-0.0087, -0.0054] |
| pseudotask/tol0.001/m2 - residual | +0.0018 [-0.0003, +0.0039] | -0.0043 [-0.0111, +0.0025] | +0.0010 [-0.0019, +0.0039] | -0.0004 [-0.0032, +0.0025] |
| pseudotask/tol0.001/m4 - anchor | -0.0015 [-0.0073, +0.0043] | +0.0085 [+0.0018, +0.0152] | -0.0110 [-0.0137, -0.0083] | -0.0106 [-0.0126, -0.0086] |
| pseudotask/tol0.001/m4 - cka | -0.0096 [-0.0143, -0.0049] | +0.0003 [-0.0063, +0.0070] | -0.0094 [-0.0119, -0.0068] | -0.0082 [-0.0108, -0.0056] |
| pseudotask/tol0.001/m4 - independent | -0.0065 [-0.0118, -0.0013] | -0.0327 [-0.0461, -0.0192] | +0.0089 [+0.0046, +0.0132] | +0.0066 [+0.0024, +0.0107] |
| pseudotask/tol0.001/m4 - random | +0.0007 [-0.0013, +0.0026] | +0.0037 [-0.0002, +0.0075] | -0.0069 [-0.0090, -0.0047] | -0.0062 [-0.0080, -0.0045] |
| pseudotask/tol0.001/m4 - residual | -0.0007 [-0.0029, +0.0015] | -0.0118 [-0.0197, -0.0040] | +0.0057 [+0.0036, +0.0079] | +0.0043 [+0.0012, +0.0074] |

Every bank minus anchor:

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| duplicate/m2 | -0.0000 [-0.0056, +0.0055] | +0.0030 [-0.0010, +0.0070] | +0.0001 [+0.0000, +0.0002] |
| duplicate/m4 | -0.0017 [-0.0078, +0.0044] | +0.0038 [-0.0004, +0.0081] | +0.0002 [+0.0001, +0.0003] |
| independent/m2 | +0.0042 [-0.0008, +0.0092] | +0.0202 [+0.0072, +0.0331] | -0.0214 [-0.0247, -0.0181] |
| independent/m4 | +0.0050 [-0.0015, +0.0115] | +0.0412 [+0.0272, +0.0552] | -0.0199 [-0.0256, -0.0142] |
| pseudotask/tol0.001/m2 | +0.0020 [-0.0037, +0.0078] | +0.0053 [-0.0007, +0.0114] | -0.0091 [-0.0119, -0.0063] |
| pseudotask/tol0.001/m4 | -0.0015 [-0.0073, +0.0043] | +0.0085 [+0.0018, +0.0152] | -0.0110 [-0.0137, -0.0083] |
| residual/tol0.001/m2 | +0.0002 [-0.0047, +0.0052] | +0.0097 [+0.0049, +0.0144] | -0.0101 [-0.0121, -0.0081] |
| residual/tol0.001/m4 | -0.0009 [-0.0068, +0.0051] | +0.0203 [+0.0147, +0.0259] | -0.0167 [-0.0195, -0.0139] |
| cka/tol0.001/m2 | +0.0026 [-0.0021, +0.0073] | +0.0055 [+0.0023, +0.0087] | -0.0009 [-0.0017, -0.0000] |
| cka/tol0.001/m4 | +0.0081 [+0.0012, +0.0150] | +0.0082 [+0.0036, +0.0128] | -0.0017 [-0.0024, -0.0010] |
| random/tol0.001/m2 | -0.0004 [-0.0054, +0.0046] | +0.0028 [+0.0000, +0.0056] | -0.0020 [-0.0028, -0.0013] |
| random/tol0.001/m4 | -0.0022 [-0.0082, +0.0038] | +0.0048 [+0.0005, +0.0091] | -0.0042 [-0.0052, -0.0031] |

Every bank minus the duplicated anchor of the same size (anchor repeated 3 or 5 times):

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| independent/m2 | +0.0042 [-0.0007, +0.0092] | +0.0172 [+0.0036, +0.0307] | -0.0215 [-0.0249, -0.0181] |
| independent/m4 | +0.0067 [+0.0021, +0.0113] | +0.0373 [+0.0234, +0.0513] | -0.0201 [-0.0258, -0.0144] |
| pseudotask/tol0.001/m2 | +0.0021 [+0.0003, +0.0038] | +0.0023 [+0.0001, +0.0045] | -0.0092 [-0.0121, -0.0063] |
| pseudotask/tol0.001/m4 | +0.0002 [-0.0014, +0.0017] | +0.0047 [+0.0008, +0.0086] | -0.0112 [-0.0140, -0.0084] |
| residual/tol0.001/m2 | +0.0003 [-0.0016, +0.0022] | +0.0067 [+0.0011, +0.0122] | -0.0102 [-0.0122, -0.0082] |
| residual/tol0.001/m4 | +0.0008 [-0.0006, +0.0023] | +0.0165 [+0.0093, +0.0237] | -0.0169 [-0.0198, -0.0140] |
| cka/tol0.001/m2 | +0.0027 [-0.0036, +0.0089] | +0.0025 [-0.0013, +0.0063] | -0.0010 [-0.0019, -0.0001] |
| cka/tol0.001/m4 | +0.0098 [+0.0058, +0.0137] | +0.0043 [+0.0009, +0.0078] | -0.0019 [-0.0026, -0.0011] |
| random/tol0.001/m2 | -0.0004 [-0.0018, +0.0010] | -0.0002 [-0.0019, +0.0016] | -0.0021 [-0.0029, -0.0014] |
| random/tol0.001/m4 | -0.0005 [-0.0020, +0.0010] | +0.0010 [-0.0007, +0.0027] | -0.0044 [-0.0054, -0.0033] |

### cg50 (as main at tol 1e-3, 50 CG steps)

#### breast-cancer (seeds 0-9, n=10)

| bank | probe_low | probe_full | pseudo_heldout | pseudo_steering | held-out drift (max) | accept | wall s |
|---|---|---|---|---|---|---|---|
| raw | 0.9284 | 0.9302 |  |  |  |  |  |
| anchor | 0.9277 | 0.9302 | 0.1990 | 0.2400 | 0 |  |  |
| duplicate/m2 | 0.9351 | 0.9395 | 0.1980 | 0.2386 |  |  |  |
| duplicate/m4 | 0.9407 | 0.9442 | 0.1985 | 0.2392 |  |  |  |
| independent/m2 | 0.9395 | 0.9407 | 0.1789 | 0.2125 |  |  | 1.3 |
| independent/m4 | 0.9430 | 0.9430 | 0.1687 | 0.1991 |  |  | 2.6 |
| pseudotask/tol0.001/m2 | 0.9356 | 0.9407 | 0.1920 | 0.2111 | 0.0014 | 1 | 3.1 |
| pseudotask/tol0.001/m4 | 0.9412 | 0.9442 | 0.1895 | 0.1930 | 0.0014 | 1 | 6.3 |
| residual/tol0.001/m2 | 0.9363 | 0.9419 | 0.1913 | 0.2304 | 0.0014 | 1 | 2.5 |
| residual/tol0.001/m4 | 0.9409 | 0.9442 | 0.1864 | 0.2246 | 0.0015 | 1 | 5.1 |
| cka/tol0.001/m2 | 0.9363 | 0.9395 | 0.1971 | 0.2377 | 0.00015 | 1 | 2.5 |
| cka/tol0.001/m4 | 0.9414 | 0.9453 | 0.1965 | 0.2370 | 0.00017 | 1 | 5.1 |
| random/tol0.001/m2 | 0.9351 | 0.9395 | 0.1979 | 0.2385 | 2.2e-05 | 1 | 2.6 |
| random/tol0.001/m4 | 0.9407 | 0.9442 | 0.1983 | 0.2391 | 2.3e-05 | 1 | 5.1 |

Paired differences, pseudotask minus reference (negative is better for pseudo-task losses, positive is better for probes):

| comparison | probe_low | probe_full | pseudo_heldout | pseudo_steering |
|---|---|---|---|---|
| pseudotask/tol0.001/m2 - anchor | +0.0079 [+0.0040, +0.0118] | +0.0105 [+0.0005, +0.0204] | -0.0070 [-0.0092, -0.0047] | -0.0289 [-0.0340, -0.0238] |
| pseudotask/tol0.001/m2 - cka | -0.0007 [-0.0045, +0.0031] | +0.0012 [-0.0015, +0.0038] | -0.0051 [-0.0068, -0.0034] | -0.0266 [-0.0316, -0.0216] |
| pseudotask/tol0.001/m2 - independent | -0.0040 [-0.0070, -0.0009] | +0.0000 [-0.0039, +0.0039] | +0.0131 [+0.0101, +0.0161] | -0.0014 [-0.0071, +0.0042] |
| pseudotask/tol0.001/m2 - random | +0.0005 [-0.0002, +0.0012] | +0.0012 [-0.0015, +0.0038] | -0.0058 [-0.0078, -0.0039] | -0.0274 [-0.0324, -0.0224] |
| pseudotask/tol0.001/m2 - residual | -0.0007 [-0.0021, +0.0007] | -0.0012 [-0.0038, +0.0015] | +0.0008 [-0.0019, +0.0035] | -0.0193 [-0.0237, -0.0149] |
| pseudotask/tol0.001/m4 - anchor | +0.0135 [+0.0069, +0.0200] | +0.0140 [+0.0037, +0.0242] | -0.0095 [-0.0128, -0.0061] | -0.0470 [-0.0555, -0.0384] |
| pseudotask/tol0.001/m4 - cka | -0.0002 [-0.0032, +0.0027] | -0.0012 [-0.0038, +0.0015] | -0.0070 [-0.0094, -0.0045] | -0.0440 [-0.0530, -0.0349] |
| pseudotask/tol0.001/m4 - independent | -0.0019 [-0.0061, +0.0023] | +0.0012 [-0.0050, +0.0073] | +0.0209 [+0.0174, +0.0243] | -0.0061 [-0.0137, +0.0015] |
| pseudotask/tol0.001/m4 - random | +0.0005 [-0.0006, +0.0015] | +0.0000 [+0.0000, +0.0000] | -0.0088 [-0.0111, -0.0065] | -0.0461 [-0.0554, -0.0367] |
| pseudotask/tol0.001/m4 - residual | +0.0002 [-0.0012, +0.0017] | +0.0000 [+0.0000, +0.0000] | +0.0031 [+0.0004, +0.0058] | -0.0316 [-0.0385, -0.0247] |

Every bank minus anchor:

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| duplicate/m2 | +0.0074 [+0.0032, +0.0117] | +0.0093 [-0.0001, +0.0187] | -0.0010 [-0.0032, +0.0011] |
| duplicate/m4 | +0.0130 [+0.0067, +0.0194] | +0.0140 [+0.0037, +0.0242] | -0.0005 [-0.0035, +0.0025] |
| independent/m2 | +0.0119 [+0.0072, +0.0165] | +0.0105 [+0.0032, +0.0177] | -0.0201 [-0.0230, -0.0172] |
| independent/m4 | +0.0153 [+0.0090, +0.0217] | +0.0128 [+0.0036, +0.0219] | -0.0303 [-0.0341, -0.0265] |
| pseudotask/tol0.001/m2 | +0.0079 [+0.0040, +0.0118] | +0.0105 [+0.0005, +0.0204] | -0.0070 [-0.0092, -0.0047] |
| pseudotask/tol0.001/m4 | +0.0135 [+0.0069, +0.0200] | +0.0140 [+0.0037, +0.0242] | -0.0095 [-0.0128, -0.0061] |
| residual/tol0.001/m2 | +0.0086 [+0.0045, +0.0127] | +0.0116 [+0.0029, +0.0204] | -0.0077 [-0.0116, -0.0039] |
| residual/tol0.001/m4 | +0.0133 [+0.0062, +0.0204] | +0.0140 [+0.0037, +0.0242] | -0.0126 [-0.0162, -0.0090] |
| cka/tol0.001/m2 | +0.0086 [+0.0029, +0.0143] | +0.0093 [+0.0007, +0.0179] | -0.0019 [-0.0034, -0.0004] |
| cka/tol0.001/m4 | +0.0137 [+0.0060, +0.0214] | +0.0151 [+0.0047, +0.0255] | -0.0025 [-0.0046, -0.0004] |
| random/tol0.001/m2 | +0.0074 [+0.0032, +0.0117] | +0.0093 [-0.0001, +0.0187] | -0.0011 [-0.0033, +0.0011] |
| random/tol0.001/m4 | +0.0130 [+0.0067, +0.0194] | +0.0140 [+0.0037, +0.0242] | -0.0007 [-0.0037, +0.0024] |

Every bank minus the duplicated anchor of the same size (anchor repeated 3 or 5 times):

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| independent/m2 | +0.0044 [+0.0012, +0.0076] | +0.0012 [-0.0036, +0.0059] | -0.0190 [-0.0212, -0.0168] |
| independent/m4 | +0.0023 [-0.0014, +0.0061] | -0.0012 [-0.0073, +0.0050] | -0.0298 [-0.0326, -0.0270] |
| pseudotask/tol0.001/m2 | +0.0005 [-0.0002, +0.0012] | +0.0012 [-0.0015, +0.0038] | -0.0059 [-0.0078, -0.0040] |
| pseudotask/tol0.001/m4 | +0.0005 [-0.0006, +0.0015] | +0.0000 [+0.0000, +0.0000] | -0.0089 [-0.0112, -0.0067] |
| residual/tol0.001/m2 | +0.0012 [-0.0003, +0.0026] | +0.0023 [-0.0012, +0.0058] | -0.0067 [-0.0093, -0.0042] |
| residual/tol0.001/m4 | +0.0002 [-0.0012, +0.0017] | +0.0000 [+0.0000, +0.0000] | -0.0121 [-0.0142, -0.0099] |
| cka/tol0.001/m2 | +0.0012 [-0.0027, +0.0050] | +0.0000 [-0.0039, +0.0039] | -0.0009 [-0.0017, -0.0001] |
| cka/tol0.001/m4 | +0.0007 [-0.0022, +0.0036] | +0.0012 [-0.0015, +0.0038] | -0.0020 [-0.0031, -0.0009] |
| random/tol0.001/m2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0001 [-0.0002, -0.0000] |
| random/tol0.001/m4 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0002, -0.0001] |

#### synthetic (seeds 0-9, n=10)

| bank | probe_low | probe_full | pseudo_heldout | pseudo_steering | held-out drift (max) | accept | wall s |
|---|---|---|---|---|---|---|---|
| raw | 0.6908 | 0.7690 |  |  |  |  |  |
| anchor | 0.6816 | 0.7247 | 0.7892 | 0.7898 | 0 |  |  |
| duplicate/m2 | 0.6816 | 0.7277 | 0.7893 | 0.7898 |  |  |  |
| duplicate/m4 | 0.6799 | 0.7285 | 0.7894 | 0.7899 |  |  |  |
| independent/m2 | 0.6858 | 0.7448 | 0.7678 | 0.7715 |  |  | 1.2 |
| independent/m4 | 0.6866 | 0.7658 | 0.7693 | 0.7726 |  |  | 2.3 |
| pseudotask/tol0.001/m2 | 0.6818 | 0.7293 | 0.7821 | 0.7826 | 0.00074 | 1 | 3.3 |
| pseudotask/tol0.001/m4 | 0.6794 | 0.7287 | 0.7812 | 0.7813 | 0.00074 | 1 | 6.4 |
| residual/tol0.001/m2 | 0.6818 | 0.7325 | 0.7858 | 0.7872 | 0.001 | 1 | 2.9 |
| residual/tol0.001/m4 | 0.6795 | 0.7403 | 0.7812 | 0.7823 | 0.001 | 1 | 5.6 |
| cka/tol0.001/m2 | 0.6822 | 0.7280 | 0.7890 | 0.7893 | 9.4e-05 | 1 | 3 |
| cka/tol0.001/m4 | 0.6800 | 0.7290 | 0.7888 | 0.7892 | 9.8e-05 | 1 | 5.9 |
| random/tol0.001/m2 | 0.6814 | 0.7275 | 0.7893 | 0.7898 | 1.5e-05 | 1 | 2.8 |
| random/tol0.001/m4 | 0.6799 | 0.7287 | 0.7893 | 0.7898 | 1.6e-05 | 1 | 5.8 |

Paired differences, pseudotask minus reference (negative is better for pseudo-task losses, positive is better for probes):

| comparison | probe_low | probe_full | pseudo_heldout | pseudo_steering |
|---|---|---|---|---|
| pseudotask/tol0.001/m2 - anchor | +0.0002 [-0.0056, +0.0060] | +0.0047 [-0.0006, +0.0100] | -0.0072 [-0.0087, -0.0057] | -0.0072 [-0.0082, -0.0061] |
| pseudotask/tol0.001/m2 - cka | -0.0003 [-0.0027, +0.0020] | +0.0013 [-0.0018, +0.0045] | -0.0070 [-0.0085, -0.0054] | -0.0067 [-0.0079, -0.0056] |
| pseudotask/tol0.001/m2 - independent | -0.0040 [-0.0090, +0.0010] | -0.0155 [-0.0310, +0.0000] | +0.0142 [+0.0111, +0.0174] | +0.0111 [+0.0067, +0.0156] |
| pseudotask/tol0.001/m2 - random | +0.0004 [-0.0009, +0.0018] | +0.0018 [-0.0010, +0.0047] | -0.0072 [-0.0088, -0.0057] | -0.0072 [-0.0081, -0.0062] |
| pseudotask/tol0.001/m2 - residual | +0.0000 [-0.0014, +0.0015] | -0.0032 [-0.0076, +0.0012] | -0.0038 [-0.0055, -0.0020] | -0.0046 [-0.0059, -0.0032] |
| pseudotask/tol0.001/m4 - anchor | -0.0022 [-0.0085, +0.0040] | +0.0040 [-0.0011, +0.0091] | -0.0080 [-0.0099, -0.0061] | -0.0084 [-0.0097, -0.0072] |
| pseudotask/tol0.001/m4 - cka | -0.0006 [-0.0021, +0.0008] | -0.0003 [-0.0028, +0.0021] | -0.0076 [-0.0096, -0.0056] | -0.0079 [-0.0093, -0.0064] |
| pseudotask/tol0.001/m4 - independent | -0.0072 [-0.0125, -0.0020] | -0.0372 [-0.0510, -0.0233] | +0.0119 [+0.0069, +0.0170] | +0.0087 [+0.0045, +0.0130] |
| pseudotask/tol0.001/m4 - random | -0.0005 [-0.0016, +0.0006] | +0.0000 [-0.0025, +0.0025] | -0.0081 [-0.0100, -0.0061] | -0.0085 [-0.0096, -0.0073] |
| pseudotask/tol0.001/m4 - residual | -0.0001 [-0.0014, +0.0012] | -0.0117 [-0.0169, -0.0065] | -0.0000 [-0.0021, +0.0021] | -0.0010 [-0.0031, +0.0011] |

Every bank minus anchor:

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| duplicate/m2 | -0.0000 [-0.0056, +0.0055] | +0.0030 [-0.0010, +0.0070] | +0.0001 [+0.0000, +0.0002] |
| duplicate/m4 | -0.0017 [-0.0078, +0.0044] | +0.0038 [-0.0004, +0.0081] | +0.0002 [+0.0001, +0.0003] |
| independent/m2 | +0.0042 [-0.0008, +0.0092] | +0.0202 [+0.0072, +0.0331] | -0.0214 [-0.0247, -0.0181] |
| independent/m4 | +0.0050 [-0.0015, +0.0115] | +0.0412 [+0.0272, +0.0552] | -0.0199 [-0.0256, -0.0142] |
| pseudotask/tol0.001/m2 | +0.0002 [-0.0056, +0.0060] | +0.0047 [-0.0006, +0.0100] | -0.0072 [-0.0087, -0.0057] |
| pseudotask/tol0.001/m4 | -0.0022 [-0.0085, +0.0040] | +0.0040 [-0.0011, +0.0091] | -0.0080 [-0.0099, -0.0061] |
| residual/tol0.001/m2 | +0.0002 [-0.0059, +0.0063] | +0.0078 [+0.0026, +0.0130] | -0.0034 [-0.0043, -0.0025] |
| residual/tol0.001/m4 | -0.0021 [-0.0084, +0.0041] | +0.0157 [+0.0110, +0.0203] | -0.0080 [-0.0092, -0.0068] |
| cka/tol0.001/m2 | +0.0005 [-0.0037, +0.0048] | +0.0033 [-0.0003, +0.0069] | -0.0002 [-0.0004, -0.0000] |
| cka/tol0.001/m4 | -0.0016 [-0.0080, +0.0048] | +0.0043 [-0.0001, +0.0088] | -0.0004 [-0.0007, -0.0001] |
| random/tol0.001/m2 | -0.0002 [-0.0057, +0.0053] | +0.0028 [-0.0010, +0.0067] | +0.0001 [-0.0000, +0.0002] |
| random/tol0.001/m4 | -0.0017 [-0.0079, +0.0044] | +0.0040 [-0.0004, +0.0084] | +0.0001 [-0.0000, +0.0002] |

Every bank minus the duplicated anchor of the same size (anchor repeated 3 or 5 times):

| bank | probe_low | probe_full | pseudo_heldout |
|---|---|---|---|
| independent/m2 | +0.0042 [-0.0007, +0.0092] | +0.0172 [+0.0036, +0.0307] | -0.0215 [-0.0249, -0.0181] |
| independent/m4 | +0.0067 [+0.0021, +0.0113] | +0.0373 [+0.0234, +0.0513] | -0.0201 [-0.0258, -0.0144] |
| pseudotask/tol0.001/m2 | +0.0002 [-0.0011, +0.0016] | +0.0017 [-0.0012, +0.0045] | -0.0073 [-0.0088, -0.0057] |
| pseudotask/tol0.001/m4 | -0.0005 [-0.0017, +0.0006] | +0.0002 [-0.0023, +0.0026] | -0.0082 [-0.0102, -0.0062] |
| residual/tol0.001/m2 | +0.0002 [-0.0011, +0.0015] | +0.0048 [+0.0011, +0.0086] | -0.0035 [-0.0043, -0.0027] |
| residual/tol0.001/m4 | -0.0004 [-0.0019, +0.0010] | +0.0118 [+0.0073, +0.0164] | -0.0082 [-0.0093, -0.0070] |
| cka/tol0.001/m2 | +0.0006 [-0.0014, +0.0025] | +0.0003 [-0.0004, +0.0011] | -0.0003 [-0.0005, -0.0002] |
| cka/tol0.001/m4 | +0.0001 [-0.0009, +0.0011] | +0.0005 [-0.0010, +0.0020] | -0.0006 [-0.0009, -0.0003] |
| random/tol0.001/m2 | -0.0002 [-0.0004, +0.0000] | -0.0002 [-0.0015, +0.0011] | -0.0000 [-0.0001, +0.0000] |
| random/tol0.001/m4 | -0.0000 [-0.0004, +0.0004] | +0.0002 [-0.0005, +0.0008] | -0.0001 [-0.0001, -0.0000] |
