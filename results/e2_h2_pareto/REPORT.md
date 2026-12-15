# E2: H2 drift-versus-gain Pareto frontier and baselines

## Question

Does the steering objective matter? H2 predicts that residual-novelty and logdet steering give larger out-of-sample probe gains than CKA steering and random perturbation **at the same held-out teacher drift**, and that a diversity-regularised distillation baseline reaches similar gains only at higher compute. The second question is whether in-sample (steering-row) residual novelty overstates out-of-sample novelty.

## Short answer

- **Breast-cancer can't answer H2.** Every method, including the plain random direction, perturb-then-restore and the independent ensemble, gets the same +1.1 to +1.7 points over the anchor. **Concatenating exact copies of the anchor gets the same gain.** It comes from how the fixed-C probe treats repeated blocks, not from new information (details under "Probe artefact" below).
- **On synthetic at full labels, H2 holds for the drift frontier.** Logdet and residual dominate CKA, random and perturb-then-restore at every drift level. At matched settings (step 0.2, tolerance 1e-2, 4 members) logdet beats CKA by +4.1 ± 1.2 points and random by +4.9 ± 2.0. Residual beats CKA by +3.0 ± 1.9 and random by +3.7 ± 1.5. Logdet's frontier lies above residual's at drift above about 1e-3.
- **At 64 labels on synthetic the ranking reverses.** No HNC bank beats the anchor reliably, and CKA has the best low-label frontier. Residual and logdet are 0.1 to 0.7 points worse than CKA at matched settings. With 40 steps, residual reaches very high novelty (0.80 out-of-sample) but no low-label gain. This is the "novel residual variance can be nuisance" failure mode named in EXPERIMENTS.md.
- **HNC reaches the independent ensemble's gain at about 10 times lower drift, but it isn't cheaper here.**
  - Logdet with 4 members gets +4.9 points at held-out MSE 8e-3 with 10 steps, and +6.7 at 2e-2 with 40 steps. The independent ensemble gets +3.6 at 9.6e-2. At 40 steps logdet beats the independent ensemble by +3.1 ± 1.2 points.
  - Pretraining an independent member takes under 1 s on this tiny MLP. Four HNC members take 4 to 5 s with 10 steps and 10 to 45 s with 40 steps.
- **Diversity-regularised distillation doesn't reach HNC's gains at comparable drift.** Its best result (+5.4 ± 2.1 at full labels, 300 steps, diversity weight 1) comes at held-out MSE 0.2, which is 25 times the drift of logdet at a similar gain. Its compute (4.5 to 19 s for 4 members) is in the same range as HNC's.
- **In-sample residual novelty overstates out-of-sample novelty, by a factor of about 1.2 to 1.9.**
  - The overstatement is largest for the residual objective itself (1.4 to 1.9 times) and for diversity-regularised distillation on breast-cancer (1.7 to 2.2 times). Logdet's is smaller (about 1.24 times).
  - CKA steering, random steering and independent members show none (ratio 0.5 to 1.0).
  - Steering on a novelty score inflates that same score on the steering rows, so novelty should always be reported on disjoint rows.

**Verdict on H2: partly supported, only for synthetic data at full labels, and not robust to label budget.** The objective clearly matters for the full-label drift frontier: logdet ≥ residual > CKA > random ≈ perturb-then-restore ≈ 0. That ordering doesn't carry over to 64 labels, and the real-data table (breast-cancer) is uninformative with this probe. The distillation half of H2 is supported in a weaker form: distillation needs far more drift for similar gains, but not clearly more compute.

## Setup

- Code: `hnc_repr/baselines.py` (perturb-then-restore with no curvature projection, and diversity-regularised distillation) and `hnc_repr/experiments/h2_pareto.py` (sweep driver, analysis, plots). Tests are in `tests/test_baselines.py`.
- Datasets: `synthetic` (4,000 rows) and `breast-cancer` (569 rows). Seeds 0 to 4. Anchor, splits, corruption draws and teacher outputs are built exactly as in `tabular.main` (width 64, embedding 16, 300 pretraining steps, corruption 0.3, damping 1e-3, 12 CG steps, 10 continuation steps per member, step 0 undirected).
- Members: each method builds 4 members sequentially. The 2-member bank is the first two of those, so members 2 and 4 share endpoints within a seed and config.
- Main grid (brief): drift tolerance {1e-5, 1e-4, 1e-3, 1e-2} × step size {0.05, 0.1, 0.2} for objectives cka, residual, logdet and random, plus perturb-then-restore. Distillation: diversity weight {0, 0.1, 1} × {300, 1000} steps. Independent ensemble: members pretrained with seeds seed+100+i, as in `tabular.main`.
- Added control, **duplicate anchor**: the anchor repeated k times. It has zero drift and zero novelty, so it isolates what concatenation alone does to the probe.
- Supplementary sweeps, on tolerance {1e-4, 1e-3, 1e-2} × step {0.1, 0.2}:
  - **40 continuation steps** (`steps40/`), because 10 steps barely leave the anchor.
  - **50 CG iterations** (`cg50/`), following E4's finding that 12 CG steps leave the projection unsolved.
- Probes: `probes.probe` with fixed C = 1.0 (E1's tuned evaluation hasn't merged).
  - The probe pool is the original probe-train and probe-test partitions combined, so no probe row is used for pretraining or steering. That is 1,200 rows for synthetic and 171 for breast-cancer.
  - The pool is split 10 times, 50/50 stratified. "full" trains on the whole train half and "64" on a class-covering 64-row subset of it.
  - Accuracy is averaged over the 10 splits. All methods use the same splits within a seed, so differences are paired. This departs from the single 86-row test split in `tabular.main`, to cut probe noise.
- Drift: the tolerance applies to the half-MSE of the full source output (reconstruction and mask logits) on the 2 × 256 steering inputs (clean and corrupted). That definition is shared by `continuation_step`, perturb-then-restore and the distillation loss. Reported drift is the held-out teacher MSE (no half) on source hold-out rows (clean and corrupted), averaged over members.
- Novelty: `residual_novelty` of each new member against all earlier members (anchor first).
  - In-sample uses the steering rows.
  - Out-of-sample uses clean rows disjoint from steering: the pretraining pool plus the source hold-out, 1,600 + 400 rows for synthetic and 227 + 56 for breast-cancer.
  - "Hold-out only" uses just the source hold-out rows.
- Statistics: every number is a mean over 5 seeds ± the 95% t-interval half-width. A difference is a paired per-seed difference.

Run it with:

```
python -m hnc_repr.experiments.h2_pareto run --out results/e2_h2_pareto --workers 4
python -m hnc_repr.experiments.h2_pareto run --out results/e2_h2_pareto/steps40 --steps 40 --tolerances 1e-4 1e-3 1e-2 --step-sizes 0.1 0.2 --methods cka residual logdet random perturb_restore duplicate independent
python -m hnc_repr.experiments.h2_pareto run --out results/e2_h2_pareto/cg50 --cg-steps 50 --tolerances 1e-4 1e-3 1e-2 --step-sizes 0.1 0.2 --methods cka residual logdet random duplicate independent
python -m hnc_repr.experiments.h2_pareto combine --out results/e2_h2_pareto
```

The main grid took about 30 min on 4 cores, the 40-step grid about 45 min and the CG-50 grid about 20 min.

## Pareto plots

- `pareto_combined_full.png` and `pareto_combined_l64.png` show the members=4 Pareto fronts for all three sweeps, with the independent ensemble (star) and the duplicate-anchor control (dashed line).
- `pareto_full.png` and `pareto_l64.png` (main grid), and the same files in `steps40/` and `cg50/`, show every configuration for members 2 and 4.

![full labels](pareto_combined_full.png)
![64 labels](pareto_combined_l64.png)

## Results (members = 4)

Gain is in accuracy points over the anchor alone. "vs indep." is the paired difference against the independent ensemble of the same size. The full tables for members 2 and 4 and every config are in `tables.md`, `steps40/tables.md` and `cg50/tables.md`.

### Synthetic

| sweep | method | config | held-out MSE | gain, full | vs indep., full | gain, 64 | vs indep., 64 | wall s (4 members) |
|---|---|---|---|---|---|---|---|---|
| - | duplicate anchor | - | 0 | +0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.1 ± 0.4 | 0 |
| - | independent | - | 9.6e-2 | +3.6 ± 0.7 | 0 | +0.3 ± 0.6 | 0 | 3.2 |
| 10 steps | random | 0.2 / 1e-2 | 1.4e-4 | -0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.1 ± 0.3 | 3.5 |
| 10 steps | perturb-restore | 0.2 / 1e-2 | 3.3e-4 | -0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.0 ± 0.2 | 1.9 |
| 10 steps | cka | 0.2 / 1e-2 | 1.2e-3 | +0.7 ± 1.0 | -2.8 ± 0.6 | +0.1 ± 0.4 | -0.3 ± 0.5 | 3.5 |
| 10 steps | residual | 0.2 / 1e-2 | 7.1e-3 | +3.7 ± 1.5 | +0.1 ± 1.5 | -0.2 ± 1.0 | -0.6 ± 1.0 | 4.5 |
| 10 steps | logdet | 0.2 / 1e-2 | 8.2e-3 | +4.9 ± 2.0 | +1.3 ± 1.7 | -0.2 ± 0.5 | -0.6 ± 0.2 | 5.0 |
| 10 steps | distill | 300 steps, λ=1 | 2.1e-1 | +5.4 ± 2.1 | +1.8 ± 1.9 | +0.3 ± 1.6 | -0.0 ± 1.5 | 5.5 |
| 10 steps | distill | 1000 steps, λ=0.1 | 1.2e-2 | +0.4 ± 0.3 | -3.1 ± 0.5 | -2.0 ± 0.5 | -2.3 ± 0.7 | 17.9 |
| 40 steps | cka | 0.1 / 1e-2 | 6.9e-3 | +1.4 ± 1.3 | -2.1 ± 1.4 | +0.6 ± 0.8 | - | 9 |
| 40 steps | residual | 0.2 / 1e-2 | 2.0e-2 | +3.8 ± 1.7 | +0.3 ± 1.9 | -0.3 ± 2.1 | - | 11 |
| 40 steps | logdet | 0.1 / 1e-2 | 1.7e-2 | +6.4 ± 1.2 | +2.9 ± 1.0 | +0.2 ± 0.4 | - | 11 |
| 40 steps | logdet | 0.2 / 1e-2 | 2.0e-2 | +6.7 ± 1.3 | +3.1 ± 1.2 | +0.3 ± 0.6 | - | 44 |
| CG 50 | cka | 0.2 / 1e-2 | 4.2e-4 | +0.2 ± 0.3 | -3.4 ± 0.6 | -0.1 ± 0.4 | - | 9 |
| CG 50 | residual | 0.2 / 1e-2 | 2.6e-3 | +2.4 ± 0.7 | -1.2 ± 1.2 | -0.5 ± 0.9 | - | 10 |
| CG 50 | logdet | 0.2 / 1e-2 | 2.1e-3 | +3.4 ± 0.8 | -0.2 ± 0.9 | -0.7 ± 0.5 | - | 11 |

Config is step size / tolerance, or distillation steps and diversity weight λ. In the 40-step and CG-50 sweeps the independent-ensemble column for 64 labels is in their own `tables.md`, which reruns the same independent and duplicate controls.

**Paired method differences on synthetic, members = 4, full labels, at matched config (step 0.2, tolerance 1e-2):**

| comparison | 10 steps | 40 steps |
|---|---|---|
| logdet − cka | +4.14 ± 1.24 | +5.47 ± 0.78 |
| residual − cka | +2.98 ± 1.87 | +2.61 ± 1.57 |
| logdet − random | +4.91 ± 2.03 | +6.62 ± 1.14 |
| residual − random | +3.74 ± 1.46 | +3.76 ± 1.52 |
| residual − duplicate anchor | +3.71 ± 1.48 | +3.83 ± 1.60 |
| logdet − independent | +1.30 ± 1.69 | +3.12 ± 1.15 |
| residual − independent | +0.13 ± 1.46 | +0.26 ± 1.87 |
| random − perturb-restore (config-averaged) | -0.02 ± 0.02 | - |

At matched config, CKA endpoints also drift less than residual or logdet ones, so part of this gap is "moved further". The Pareto plot is the fairer comparison, and it shows the same ordering at full labels across the whole drift range CKA reaches.

**64 labels, same settings:** residual − cka is -0.30 ± 0.89 (10 steps), +1.29 ± 2.33 (40 steps) and -0.42 ± 0.71 (CG 50). Logdet − cka is -0.32 ± 0.38, +1.91 ± 0.78 and -0.67 ± 0.54. At step 0.2 and tolerance 1e-3, residual − cka is -0.72 ± 0.22 and logdet − cka is -0.69 ± 0.17 (10 steps). At low labels CKA is as good or better, except at the loosest 40-step setting, where CKA itself degrades.

### Breast-cancer

| method | config | held-out MSE | gain, full | gain, 64 |
|---|---|---|---|---|
| duplicate anchor | - | 0 | +1.4 ± 0.9 | +1.7 ± 0.9 |
| independent | - | 6.7e-2 | +1.6 ± 1.2 | +1.9 ± 1.4 |
| random, perturb-restore, cka, residual, logdet (all 10-step configs) | | 1e-5 to 1e-2 | +1.3 to +1.5 | +1.5 to +1.7 |
| residual, 40 steps | 0.2 / 1e-2 | 2.5e-2 | +0.5 ± 0.8 | +0.1 ± 1.0 |
| distill | 300 steps, λ=1 | 1.9e-1 | -0.0 ± 1.9 | -0.5 ± 1.9 |

Every steered method minus the duplicate anchor lies within ±0.3 points, with intervals of about ±0.3, except the loosest 40-step residual and CKA runs, which lose about 1 point. Independent minus duplicate is +0.12 ± 0.71. On this table, none of the expansion methods adds linearly useful information over the anchor at fixed C, so H2 can't be tested here.

### Probe artefact: duplicated blocks change the probe

`probes.probe` standardises each block and divides it by √(block width), then fits a single L2-regularised logistic regression with C = 1. Repeating the anchor k times leaves the function class unchanged but makes the L2 penalty effectively weaker, by a factor of about k+1. On breast-cancer that alone gives +1.1 points (2 copies) and +1.4 to +1.7 points (4 copies). On synthetic it gives 0 at full labels and -0.3 / -0.7 points at 64 labels. Any "bank minus anchor" number with fixed C therefore mixes regularisation strength with representation. The duplicate-anchor control, or tuned C, is needed. Random-direction HNC minus duplicate is 0.00 ± 0.05 everywhere, so undirected continuation endpoints are, for probing, the same as copies of the anchor.

## In-sample versus out-of-sample residual novelty

This table is for members = 4. In-sample novelty is on the steering rows; out-of-sample novelty is on disjoint clean rows (pretraining pool plus source hold-out).

| dataset | sweep | method | config | in-sample | out-of-sample | hold-out only | in − out | ratio |
|---|---|---|---|---|---|---|---|---|
| synthetic | 10 steps | residual | 0.2 / 1e-2 | 0.056 | 0.041 | 0.039 | +0.015 ± 0.004 | 1.38 |
| synthetic | 10 steps | logdet | 0.2 / 1e-2 | 0.022 | 0.018 | 0.017 | +0.004 ± 0.001 | 1.23 |
| synthetic | 10 steps | cka | 0.2 / 1e-2 | 0.003 | 0.004 | 0.004 | -0.001 ± 0.000 | 0.87 |
| synthetic | 10 steps | independent | - | 0.042 | 0.046 | 0.044 | -0.005 ± 0.001 | 0.90 |
| synthetic | 10 steps | distill | 1000, λ=0.1 | 0.223 | 0.171 | 0.169 | +0.052 ± 0.029 | 1.30 |
| synthetic | 10 steps | distill | 300, λ=1 | 0.542 | 0.503 | 0.466 | +0.039 ± 0.040 | 1.08 |
| synthetic | 40 steps | residual | 0.2 / 1e-2 | 0.915 | 0.796 | 0.732 | +0.119 ± 0.008 | 1.15 |
| synthetic | 40 steps | logdet | 0.2 / 1e-2 | 0.069 | 0.056 | 0.053 | +0.013 ± 0.003 | 1.23 |
| synthetic | 40 steps | cka | 0.2 / 1e-2 | 0.137 | 0.154 | 0.150 | -0.016 ± 0.017 | 0.89 |
| synthetic | CG 50 | residual | 0.2 / 1e-2 | 0.035 | 0.024 | 0.024 | +0.011 ± 0.003 | 1.46 |
| breast-cancer | 10 steps | residual | 0.2 / 1e-2 | 0.029 | 0.016 | 0.009 | +0.013 ± 0.006 | 1.86 |
| breast-cancer | 10 steps | distill | 300, λ=1 | 0.152 | 0.092 | 0.050 | +0.060 ± 0.035 | 1.65 |
| breast-cancer | 40 steps | residual | 0.2 / 1e-2 | 0.715 | 0.440 | 0.237 | +0.274 ± 0.069 | 1.62 |
| breast-cancer | 40 steps | logdet | 0.2 / 1e-2 | 0.054 | 0.040 | 0.020 | +0.014 ± 0.009 | 1.36 |

**Answer: yes, in-sample novelty overstates.** It does so for the objectives that maximise a novelty-like quantity on the steering rows (residual, logdet, distillation with a CKA penalty), and not for CKA steering or independent pretraining. The overstatement is worst on breast-cancer, which has only 114 steering rows for up to 80 existing feature dimensions. There, the hold-out-only novelty of the 40-step residual endpoints is a third of the in-sample value. Absolute novelty is also a poor guide to probe value: the 40-step residual endpoints are about 80% novel out of sample on synthetic, yet give no more full-label gain than 10-step endpoints that are 4% novel, and no low-label gain.

## Other observations

- **Tolerance rarely binds.** Most continuation steps are accepted: a mean of 9.8 of 10 in the main grid (lowest config mean 4.6), 36 of 40 in the 40-step grid, and 9.9 of 10 with CG 50. Tolerances 1e-3 and 1e-2 often give identical endpoints. Drift is mainly set by step size × number of steps, while tight tolerances (≤ 1e-4) mostly add backtracking cost: 2 to 3 times the wall time for no benefit.
- **More CG iterations move points down the same frontier.** CG 50 gave 2 to 4 times lower held-out drift and proportionally lower gain at the same nominal settings. For logdet, the CG-50 front is slightly above the 12-step front around drift 1e-3 to 2e-3. It didn't extend the frontier. E4 found that 50 CG steps increase novelty and drift. Here, at our settings, the opposite happened, so the two results are worth reconciling before choosing a default.
- **Perturb-then-restore is indistinguishable from projected random steps** (difference 0.00 ± 0.02 points) and from the duplicate anchor. Restoration pulls the unprojected perturbation back to drift of about 2e-5 to 7e-4 regardless of tolerance.
- **The mask-prediction head is uninformative.** Held-out mask accuracy is 0.689 (breast-cancer) and 0.697 (synthetic) for every endpoint and the anchor alike. That equals always predicting "not corrupted" at corruption rate 0.3, so after 300 pretraining steps the anchor hasn't learnt mask prediction. Drift is effectively measured on reconstruction plus near-constant logits.
- Held-out reconstruction MSE moves only slightly: synthetic goes from 0.554 (anchor) to 0.565 (logdet, 10 steps) and 0.584 (logdet, 40 steps). Diversity distillation with 300 steps and λ=1 goes to 0.896.

## Caveats

- Only two tables, one of them synthetic. The breast-cancer probe pool has 171 rows and the probe can't separate methods there.
- Fixed C = 1.0 with per-block scaling confounds bank size with regularisation (see the duplicate-anchor control). Gains "over anchor" should be read against the duplicate line. Rerun with E1's tuned probes when they merge.
- Wall times are single-thread, measured while 4 workers shared the machine, and for a 64-wide MLP where independent pretraining is nearly free (under 1 s per member). The compute comparison may change at realistic encoder sizes.
- The "best within drift budget" table in `tables.md` picks configs using the same seeds that report them, so it is descriptive only. The method comparisons above are at fixed, pre-set configs.
- Members 2 and 4 share endpoints, so they aren't independent replications.
- Distillation uses the pool rows with fresh corruption and AdamW at learning rate 1e-3. A better-tuned distiller might reach lower drift.
- The steps and CG sweeps used a reduced grid (tolerance 1e-4 to 1e-2, step 0.1 and 0.2).

## Notes for the README / later merge

Collected into the README ("Known pitfalls", "Solver diagnostics and the CG caveat"); cross-experiment context is in [../synthesis/REPORT.md](../synthesis/REPORT.md).

- Add the duplicate-anchor control (or tuned C) to any "bank versus anchor" comparison.
- Report out-of-sample novelty on rows disjoint from steering. Steering-row novelty is biased upwards by 1.2 to 1.9 times for novelty-seeking objectives.
- Logdet is the strongest objective for full-label gain per unit drift in this pilot. CKA is safer at 64 labels. Residual novelty can buy large out-of-sample novelty that doesn't help probes.
- With default step 0.1 and 10 steps, endpoints barely move (held-out MSE about 2e-3, novelty about 1%). Interesting regimes need step 0.2 and 40 steps, or larger.

## Files

- `raw/`, `steps40/raw/`, `cg50/raw/`: one JSON per dataset, seed and method, with per-member metrics for every config and probe scores for banks of 2 and 4.
- `summary.json`: aggregated means, CIs and paired comparisons. `tables.md`: every table.
- `pareto_*.png`: plots.
