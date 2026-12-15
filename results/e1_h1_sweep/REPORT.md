# E1: H1 low-label sweep with tuned probes

## Question

Does a bank of HNC continuation endpoints (anchor concatenated with 1, 2, 4 or 8 steered endpoints) improve frozen linear probes over the anchor alone, and does it match an independently pretrained ensemble of the same size at lower construction cost? The hypothesis was that gains appear at 16 to 128 labels and shrink with full labels.

## Verdict

**H1 is not supported in the low-label regime.** On both datasets, at 16, 32, 64 and 128 labels, no HNC bank (any objective, any member count) improves accuracy or AUROC over the anchor by a margin distinguishable from zero; the paired differences sit within about ±1 percentage point. Against an independent ensemble of equal size, HNC banks are never better at low labels and are significantly worse on the synthetic task in several cells (about −1 to −1.5 points at 16 and 32 labels). The pattern the hypothesis predicted is reversed: what gain there is appears **only with full labels** (600 rows) on the synthetic task, where residual-steered banks beat the anchor by +3.4 (1 member) to +9.3 points (8 members) and beat the independent ensemble by about +3 points at 2 and 4 members. That full-label gain needs the extra dimensions: projected back to 16 dimensions (PCA16) the bank is no better than the anchor, and a single wider anchor with the same embedding size does as well (the difference is within ±1 point for residual banks). A duplicated-anchor control (m + 1 exact copies of the anchor, same tuned probe) shows no gain over the anchor, so these differences are not a probe-scaling artefact. Random-walk endpoints do almost as well as steered ones at low labels, and CKA steering sits between random and residual at full labels. Breast cancer shows no detectable effect anywhere; with 85 labelled rows and 86 test rows it is near ceiling and underpowered. HNC endpoints are also **not cheaper** to build than independent members in this setup: per member, residual steering costs 2.1× to 2.9× an independent pretraining run, CKA 1.1× to 1.3×, random about 1×, because pretraining here is only 300 Adam steps (0.4 s). Source drift stays small (held-out teacher MSE about 2e-4 to 4e-4 for steered members and 4e-5 for random ones, relative weight distance 2% to 3%).

**Reading for the project:** with the current tiny MLP and short pretraining, null-space endpoints add linear accessibility only when there are enough labels to use the extra dimensions, and then no more than a wider single encoder does. Before more H1 sweeps, the anchor needs a realistic pretraining budget (so that the cost comparison is meaningful) and the steering objective needs to target information a low-label probe can use (E2 and E5).

## Setup

- Code: `hnc_repr/evaluation.py` (label-budget sampling with at least 2 rows per class, nested 5-fold stratified selection of C over 1e-3..1e3 by validation log loss, scaling and PCA refitted inside each fold, accuracy, AUROC, log loss) and `hnc_repr/experiments/h1_sweep.py` (driver), `hnc_repr/experiments/h1_report.py` (aggregation). Nothing in `core.py`, `tabular.py`, `probes.py` or `objectives.py` was changed.
- Command: `python -m hnc_repr.experiments.h1_sweep --workers 4` then `python -m hnc_repr.experiments.h1_report results/e1_h1_sweep`. Wall time about 13 minutes on 4 CPU cores.
- Datasets: `synthetic` (4000 rows; the test split is already 600 rows, so no resizing was needed) and `breast-cancer` (569 rows). Splits are the existing 40/20/10/15/15 partitions from `split_indices`; the 15% probe-train split is the label pool and the 15% probe-test split is the evaluation set.
- Encoder and continuation: defaults of `hnc_repr.tabular` (width 64, embedding 16, 300 pretraining steps, 10 continuation steps per member, steering size 256, CG 12, damping 1e-3, step size 0.1, tolerance 1e-4, corruption 0.3). For each seed and objective one chain of 8 endpoints is built; banks of 1, 2, 4 and 8 members are prefixes of that chain (member k is steered against the anchor and members 1..k-1, as in the pilot).
- Grid: objectives cka, residual, random; members 1, 2, 4, 8; label budgets 16, 32, 64, 128, full; seeds 0 to 4. For each seed and budget below the pool size, 5 label draws are averaged (1 draw for full labels). All representations are probed on the same draws, so differences are paired.
- Baselines in every cell: raw linear, anchor, raw + anchor, duplicated anchor (m + 1 exact copies, a control for probe-scaling artefacts), independent ensemble (anchor + m separately pretrained encoders, seeds as in the pilot), single wider anchor (embedding 16(m+1), hidden width 64√(m+1) so its parameter count roughly tracks the m+1 encoders), PCA-to-16 versions of HNC and independent banks, and raw + HNC bank.
- Statistics: per-seed values are averaged over label draws; cells show the mean paired difference across 5 seeds with a two-sided 95% t-interval (4 degrees of freedom). Bold marks intervals that exclude zero. No correction for the many cells compared, so isolated bold cells should be read as noise.

## Results

Full tables, including AUROC, log loss, duplicated-anchor, wide-anchor, PCA16 and raw + bank comparisons, are in [summary.md](summary.md); raw per-seed JSON is in `raw/`.

### Synthetic interaction task (label pool 600 rows, test 600 rows)

**HNC bank minus anchor, test accuracy (percentage points)**

| objective | members | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|---|
| cka | 1 | -1.4 [-3.4, +0.6] | -0.2 [-1.8, +1.4] | +0.0 [-0.5, +0.6] | **-0.6 [-1.2, -0.1]** | +1.5 [-0.5, +3.5] |
| cka | 2 | -0.9 [-4.2, +2.5] | -0.3 [-1.8, +1.2] | +0.2 [-1.4, +1.8] | -0.1 [-0.7, +0.4] | **+2.8 [+1.6, +3.9]** |
| cka | 4 | -0.4 [-2.8, +1.9] | -0.4 [-1.0, +0.3] | +0.8 [-0.8, +2.3] | +0.5 [-0.6, +1.5] | **+4.3 [+2.6, +6.0]** |
| cka | 8 | +0.8 [-1.1, +2.7] | **+0.1 [+0.0, +0.2]** | +0.6 [-0.5, +1.7] | +0.5 [-0.2, +1.2] | **+5.1 [+2.7, +7.4]** |
| residual | 1 | -0.8 [-1.9, +0.4] | +0.0 [-1.1, +1.2] | +0.8 [-0.6, +2.2] | -0.1 [-1.1, +0.8] | **+3.4 [+0.5, +6.3]** |
| residual | 2 | -0.5 [-1.6, +0.6] | -0.3 [-1.9, +1.3] | +0.7 [-1.9, +3.4] | +0.2 [-0.6, +0.9] | **+6.0 [+2.5, +9.5]** |
| residual | 4 | -0.7 [-3.0, +1.6] | -0.5 [-1.2, +0.2] | +0.3 [-1.7, +2.2] | +0.5 [-0.5, +1.6] | **+8.3 [+7.1, +9.5]** |
| residual | 8 | -0.1 [-0.5, +0.3] | -0.1 [-0.3, +0.1] | +0.3 [-1.1, +1.6] | +0.9 [-0.2, +2.0] | **+9.3 [+7.4, +11.1]** |
| random | 1 | -0.8 [-1.9, +0.4] | +0.1 [-1.2, +1.3] | +0.8 [-0.5, +2.0] | -0.5 [-1.1, +0.1] | +0.8 [-0.1, +1.7] |
| random | 2 | -0.5 [-1.6, +0.6] | -0.3 [-2.0, +1.4] | +0.8 [-1.9, +3.5] | -0.4 [-1.0, +0.1] | **+1.8 [+0.3, +3.3]** |
| random | 4 | -0.7 [-3.0, +1.5] | -0.5 [-1.1, +0.1] | +0.3 [-1.6, +2.1] | +0.1 [-0.3, +0.6] | **+3.1 [+1.3, +4.9]** |
| random | 8 | -0.2 [-0.5, +0.2] | -0.0 [-0.3, +0.2] | +0.3 [-1.0, +1.6] | -0.0 [-0.3, +0.2] | **+5.0 [+3.6, +6.5]** |

**HNC bank minus independent ensemble of equal size, test accuracy (percentage points)**

| objective | members | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|---|
| cka | 1 | -1.3 [-3.3, +0.7] | -1.6 [-5.2, +2.0] | **-1.1 [-1.9, -0.3]** | -0.5 [-1.2, +0.3] | -0.4 [-2.8, +2.0] |
| cka | 2 | -1.6 [-3.9, +0.8] | **-1.5 [-2.4, -0.6]** | **-1.2 [-2.3, -0.2]** | -0.4 [-1.3, +0.5] | -0.4 [-2.5, +1.7] |
| cka | 4 | -1.1 [-2.5, +0.2] | -0.7 [-1.7, +0.3] | -0.3 [-3.3, +2.6] | -0.3 [-1.8, +1.2] | -1.3 [-2.9, +0.3] |
| cka | 8 | -0.3 [-1.9, +1.4] | -0.5 [-1.4, +0.3] | +0.2 [-1.6, +1.9] | -0.4 [-1.6, +0.8] | -2.8 [-5.7, +0.0] |
| residual | 1 | -0.7 [-2.1, +0.7] | -1.4 [-4.6, +1.9] | -0.3 [-1.2, +0.6] | +0.1 [-0.2, +0.3] | +1.5 [-1.4, +4.5] |
| residual | 2 | **-1.2 [-2.1, -0.2]** | **-1.5 [-2.5, -0.4]** | -0.7 [-1.6, +0.2] | -0.1 [-0.7, +0.5] | **+2.9 [+0.2, +5.6]** |
| residual | 4 | **-1.4 [-2.5, -0.3]** | -0.8 [-1.8, +0.1] | -0.8 [-2.8, +1.1] | -0.2 [-2.1, +1.6] | **+2.8 [+1.4, +4.1]** |
| residual | 8 | -1.2 [-3.2, +0.9] | -0.7 [-1.5, +0.0] | -0.2 [-1.8, +1.5] | +0.0 [-1.7, +1.7] | +1.4 [-1.4, +4.1] |
| random | 1 | -0.7 [-2.0, +0.7] | -1.3 [-4.6, +2.0] | -0.3 [-1.2, +0.5] | -0.4 [-1.2, +0.5] | -1.1 [-2.3, +0.2] |
| random | 2 | **-1.2 [-2.2, -0.2]** | **-1.5 [-2.5, -0.4]** | -0.6 [-1.5, +0.4] | -0.7 [-1.6, +0.2] | -1.3 [-3.4, +0.7] |
| random | 4 | **-1.4 [-2.5, -0.3]** | **-0.9 [-1.7, -0.0]** | -0.8 [-2.9, +1.2] | -0.7 [-1.9, +0.6] | **-2.5 [-4.7, -0.3]** |
| random | 8 | -1.2 [-3.2, +0.8] | -0.7 [-1.5, +0.1] | -0.1 [-1.8, +1.5] | -0.9 [-2.2, +0.4] | **-2.9 [-5.1, -0.7]** |

**Mean test accuracy (%)**

| representation | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|
| raw | 59.1 | 63.6 | 68.7 | 73.3 | 77.2 |
| anchor | 59.0 | 64.3 | 67.6 | 71.2 | 72.9 |
| raw+anchor | 59.8 | 64.7 | 68.1 | 72.9 | 78.5 |
| independent/m1 | 58.9 | 65.7 | 68.7 | 71.0 | 74.8 |
| wide/m1 | 58.5 | 62.9 | 66.9 | 71.0 | 76.9 |
| hnc:cka/m1 | 57.6 | 64.1 | 67.6 | 70.6 | 74.4 |
| hnc:residual/m1 | 58.2 | 64.3 | 68.4 | 71.1 | 76.3 |
| hnc:random/m1 | 58.3 | 64.4 | 68.4 | 70.7 | 73.7 |
| independent/m2 | 59.7 | 65.5 | 69.0 | 71.5 | 76.0 |
| wide/m2 | 59.4 | 64.0 | 67.5 | 72.0 | 78.6 |
| hnc:cka/m2 | 58.1 | 64.0 | 67.8 | 71.1 | 75.7 |
| hnc:residual/m2 | 58.5 | 64.0 | 68.3 | 71.4 | 78.9 |
| hnc:random/m2 | 58.5 | 64.0 | 68.4 | 70.8 | 74.7 |
| independent/m4 | 59.7 | 64.7 | 68.7 | 72.0 | 78.5 |
| wide/m4 | 58.8 | 64.5 | 67.6 | 72.5 | 80.7 |
| hnc:cka/m4 | 58.6 | 63.9 | 68.4 | 71.7 | 77.2 |
| hnc:residual/m4 | 58.3 | 63.8 | 67.9 | 71.8 | 81.2 |
| hnc:random/m4 | 58.3 | 63.8 | 67.9 | 71.3 | 76.0 |
| independent/m8 | 60.0 | 65.0 | 68.0 | 72.1 | 80.8 |
| wide/m8 | 59.5 | 63.9 | 68.5 | 73.1 | 83.1 |
| hnc:cka/m8 | 59.8 | 64.4 | 68.2 | 71.7 | 78.0 |
| hnc:residual/m8 | 58.9 | 64.2 | 67.9 | 72.1 | 82.2 |
| hnc:random/m8 | 58.9 | 64.3 | 67.9 | 71.2 | 77.9 |

**Construction cost and source drift**

Independent pretraining: 0.42 s per member (anchor, first fit incl. warm-up: 1.46 s). Wide anchors: m1 0.46 s, m2 0.48 s, m4 0.55 s, m8 0.64 s.

| objective | HNC s/member | ratio to independent | accepted-step rate | held-out teacher MSE (mean over members) | held-out recon MSE (anchor) | held-out recon MSE (members) |
|---|---|---|---|---|---|---|
| cka | 0.54 | 1.30 | 1.00 | 2.24e-04 | 0.5535 | 0.5537 |
| residual | 1.22 | 2.92 | 0.93 | 1.93e-04 | 0.5535 | 0.5538 |
| random | 0.45 | 1.06 | 1.00 | 3.61e-05 | 0.5535 | 0.5536 |

### Breast cancer (label pool 85 rows, test 86 rows; the 128 budget exceeds the pool and is dropped)

**HNC bank minus anchor, test accuracy (percentage points)**

| objective | members | 16 | 32 | 64 | full |
|---|---|---|---|---|---|
| cka | 1 | +0.3 [-0.2, +0.8] | -0.0 [-0.4, +0.3] | +0.5 [-0.6, +1.5] | +0.2 [-1.0, +1.4] |
| cka | 2 | +0.2 [-0.2, +0.6] | +0.2 [-0.5, +0.8] | +0.4 [-0.8, +1.5] | +0.2 [-0.4, +0.9] |
| cka | 4 | -0.1 [-0.5, +0.2] | -0.2 [-0.7, +0.2] | +0.5 [-0.5, +1.5] | +0.5 [-0.3, +1.3] |
| cka | 8 | +0.2 [-0.4, +0.8] | -0.2 [-0.6, +0.2] | -0.0 [-0.5, +0.4] | +0.7 [-0.6, +2.0] |
| residual | 1 | -0.2 [-0.7, +0.3] | +0.0 [-0.3, +0.3] | +0.3 [-0.9, +1.5] | +0.5 [-0.8, +1.8] |
| residual | 2 | -0.1 [-0.4, +0.1] | -0.2 [-0.5, +0.1] | +0.3 [-0.8, +1.4] | +0.5 [-0.8, +1.8] |
| residual | 4 | -0.2 [-0.7, +0.4] | -0.2 [-0.7, +0.3] | +0.3 [-0.8, +1.5] | +0.5 [-0.3, +1.3] |
| residual | 8 | +0.1 [-0.2, +0.4] | -0.2 [-0.7, +0.3] | +0.0 [-0.3, +0.4] | +0.5 [-0.3, +1.3] |
| random | 1 | -0.2 [-0.8, +0.3] | +0.1 [-0.2, +0.4] | +0.3 [-0.8, +1.4] | +0.5 [-0.8, +1.8] |
| random | 2 | -0.1 [-0.4, +0.2] | -0.1 [-0.5, +0.3] | +0.2 [-0.9, +1.3] | +0.5 [-0.8, +1.8] |
| random | 4 | -0.2 [-0.7, +0.4] | -0.1 [-0.6, +0.3] | +0.4 [-0.7, +1.4] | +0.5 [-0.3, +1.3] |
| random | 8 | +0.0 [-0.5, +0.6] | -0.2 [-0.6, +0.2] | -0.1 [-0.4, +0.1] | +0.5 [-0.3, +1.3] |

**HNC bank minus independent ensemble of equal size, test accuracy (percentage points)**

| objective | members | 16 | 32 | 64 | full |
|---|---|---|---|---|---|
| cka | 1 | +0.5 [-0.6, +1.7] | -0.1 [-0.9, +0.6] | +0.3 [-0.5, +1.1] | -0.5 [-2.1, +1.2] |
| cka | 2 | +0.2 [-0.5, +0.9] | +0.4 [-0.7, +1.5] | +0.3 [-0.5, +1.1] | +0.0 [-1.0, +1.0] |
| cka | 4 | +0.0 [-0.1, +0.2] | -0.2 [-1.0, +0.6] | +0.6 [-0.3, +1.5] | +0.2 [-0.4, +0.9] |
| cka | 8 | +0.3 [-0.4, +1.1] | -0.2 [-1.3, +0.9] | -0.3 [-1.2, +0.6] | +0.2 [-1.3, +1.8] |
| residual | 1 | -0.0 [-1.0, +1.0] | -0.1 [-0.5, +0.3] | +0.1 [-0.6, +0.9] | -0.2 [-1.8, +1.3] |
| residual | 2 | -0.1 [-0.6, +0.3] | +0.0 [-0.8, +0.8] | +0.2 [-0.5, +0.9] | +0.2 [-1.0, +1.4] |
| residual | 4 | +0.0 [-0.6, +0.6] | -0.2 [-0.8, +0.4] | +0.5 [-0.4, +1.3] | +0.2 [-0.4, +0.9] |
| residual | 8 | +0.2 [-0.4, +0.9] | -0.2 [-1.3, +0.9] | -0.2 [-1.0, +0.6] | +0.0 [-1.0, +1.0] |
| random | 1 | -0.0 [-1.0, +1.0] | +0.0 [-0.5, +0.5] | +0.1 [-0.5, +0.8] | -0.2 [-1.8, +1.3] |
| random | 2 | -0.1 [-0.6, +0.4] | +0.1 [-0.7, +1.0] | +0.1 [-0.5, +0.7] | +0.2 [-1.0, +1.4] |
| random | 4 | +0.0 [-0.5, +0.5] | -0.1 [-0.8, +0.5] | +0.5 [-0.3, +1.3] | +0.2 [-0.4, +0.9] |
| random | 8 | +0.2 [-0.2, +0.6] | -0.2 [-1.2, +0.8] | -0.4 [-1.4, +0.6] | +0.0 [-1.0, +1.0] |

**Mean test accuracy (%)**

| representation | 16 | 32 | 64 | full |
|---|---|---|---|---|
| raw | 91.1 | 93.2 | 94.2 | 95.1 |
| anchor | 91.3 | 93.0 | 93.4 | 93.7 |
| raw+anchor | 91.6 | 92.9 | 93.9 | 94.7 |
| independent/m1 | 91.1 | 93.1 | 93.5 | 94.4 |
| wide/m1 | 91.3 | 92.7 | 93.3 | 94.0 |
| hnc:cka/m1 | 91.6 | 93.0 | 93.9 | 94.0 |
| hnc:residual/m1 | 91.1 | 93.0 | 93.7 | 94.2 |
| hnc:random/m1 | 91.1 | 93.1 | 93.7 | 94.2 |
| independent/m2 | 91.3 | 92.8 | 93.5 | 94.0 |
| wide/m2 | 91.3 | 93.1 | 93.4 | 93.5 |
| hnc:cka/m2 | 91.5 | 93.2 | 93.8 | 94.0 |
| hnc:residual/m2 | 91.2 | 92.8 | 93.7 | 94.2 |
| hnc:random/m2 | 91.2 | 92.9 | 93.6 | 94.2 |
| independent/m4 | 91.1 | 93.0 | 93.3 | 94.0 |
| wide/m4 | 91.1 | 93.1 | 93.7 | 94.2 |
| hnc:cka/m4 | 91.2 | 92.8 | 93.9 | 94.2 |
| hnc:residual/m4 | 91.1 | 92.8 | 93.7 | 94.2 |
| hnc:random/m4 | 91.1 | 92.9 | 93.8 | 94.2 |
| independent/m8 | 91.2 | 93.0 | 93.6 | 94.2 |
| wide/m8 | 91.7 | 93.3 | 94.2 | 94.0 |
| hnc:cka/m8 | 91.5 | 92.8 | 93.3 | 94.4 |
| hnc:residual/m8 | 91.4 | 92.8 | 93.4 | 94.2 |
| hnc:random/m8 | 91.3 | 92.8 | 93.3 | 94.2 |

**Construction cost and source drift**

Independent pretraining: 0.41 s per member (anchor, first fit incl. warm-up: 0.41 s). Wide anchors: m1 0.45 s, m2 0.47 s, m4 0.53 s, m8 0.62 s.

| objective | HNC s/member | ratio to independent | accepted-step rate | held-out teacher MSE (mean over members) | held-out recon MSE (anchor) | held-out recon MSE (members) |
|---|---|---|---|---|---|---|
| cka | 0.47 | 1.14 | 1.00 | 3.70e-04 | 0.3513 | 0.3517 |
| residual | 0.88 | 2.12 | 0.93 | 2.84e-04 | 0.3513 | 0.3517 |
| random | 0.37 | 0.89 | 1.00 | 3.94e-05 | 0.3513 | 0.3512 |
### Duplicated-anchor control

Added after the E2 thread found that, with the fixed C = 1 in `probes.probe`, concatenating exact copies of the anchor moves accuracy (+1.1 to +1.7 points on breast cancer). Here the control is m + 1 exact copies of the anchor, probed with the same per-block scaling and the same nested C tuning as every other representation. Because C is tuned, the duplication artefact largely disappears: duplicated anchor minus anchor is within ±0.8 points with every interval including zero, on both datasets, at every budget and member count (AUROC within ±0.4 points). Subtracting the duplicated anchor instead of the anchor therefore leaves the conclusions unchanged. On synthetic, HNC banks minus duplicated anchor stay within ±1 point at 16 to 128 labels (residual and random banks within ±0.2 points up to 64 labels, which shows that the tuned probe treats them almost exactly like copies of the anchor), and the full-label gains remain (residual +3.0 to +9.3 points, CKA +1.1 to +5.1, random +0.4 to +5.1). On breast cancer, every HNC minus duplicated-anchor difference is within ±0.5 points. A re-run with the control added reproduced all earlier numbers exactly.

**Synthetic: HNC bank minus duplicated anchor (m + 1 copies), test accuracy (percentage points)**

| objective | members | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|---|
| (any) | 1 | -0.7 [-1.8, +0.5] | -0.4 [-1.0, +0.2] | -0.8 [-1.7, +0.1] | **-0.2 [-0.4, -0.0]** | +1.1 [-0.8, +2.9] |
| (any) | 2 | -0.3 [-2.9, +2.2] | -0.0 [-0.5, +0.5] | -0.6 [-2.2, +0.9] | +0.1 [-0.1, +0.3] | **+2.6 [+0.8, +4.4]** |
| (any) | 4 | +0.3 [-0.2, +0.8] | +0.2 [-0.1, +0.4] | +0.5 [-1.0, +2.0] | +0.4 [-0.3, +1.1] | **+4.3 [+2.8, +5.8]** |
| (any) | 8 | +0.9 [-1.0, +2.7] | +0.2 [-0.0, +0.4] | **+0.4 [+0.0, +0.7]** | +0.6 [-0.0, +1.2] | **+5.1 [+2.7, +7.6]** |
| residual | 1 | -0.0 [-0.2, +0.1] | -0.2 [-0.4, +0.0] | -0.0 [-0.3, +0.3] | +0.3 [-0.4, +1.0] | +3.0 [-0.1, +6.1] |
| residual | 2 | +0.0 [-0.1, +0.1] | -0.0 [-0.1, +0.1] | -0.1 [-0.3, +0.2] | +0.4 [-0.2, +1.0] | **+5.8 [+1.9, +9.8]** |
| residual | 4 | -0.0 [-0.1, +0.1] | +0.0 [-0.1, +0.2] | -0.0 [-0.1, +0.1] | +0.4 [-0.3, +1.2] | **+8.4 [+6.7, +10.0]** |
| residual | 8 | -0.0 [-0.1, +0.1] | +0.0 [-0.1, +0.1] | +0.0 [-0.1, +0.1] | **+0.9 [+0.1, +1.8]** | **+9.3 [+7.5, +11.2]** |
| random | 1 | -0.0 [-0.1, +0.1] | -0.1 [-0.2, +0.0] | -0.0 [-0.1, +0.0] | -0.1 [-0.3, +0.1] | +0.4 [-0.2, +1.0] |
| random | 2 | -0.0 [-0.1, +0.0] | +0.0 [-0.1, +0.1] | -0.0 [-0.1, +0.1] | -0.2 [-0.4, +0.0] | +1.6 [-0.1, +3.3] |
| random | 4 | -0.0 [-0.1, +0.1] | +0.0 [-0.1, +0.1] | -0.0 [-0.1, +0.1] | +0.0 [-0.1, +0.1] | **+3.1 [+2.0, +4.3]** |
| random | 8 | -0.0 [-0.1, +0.1] | +0.0 [-0.1, +0.1] | **+0.1 [+0.0, +0.1]** | -0.0 [-0.1, +0.0] | **+5.1 [+3.6, +6.6]** |

**Synthetic: duplicated anchor minus anchor, test accuracy (percentage points; the same for every objective row, shown once per member count)**

| objective | members | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|---|
| (any) | 1 | -0.7 [-1.9, +0.5] | +0.2 [-1.1, +1.5] | +0.8 [-0.4, +2.1] | -0.5 [-1.1, +0.2] | +0.4 [-0.2, +1.0] |
| (any) | 2 | -0.5 [-1.6, +0.6] | -0.3 [-2.0, +1.3] | +0.8 [-1.8, +3.5] | -0.2 [-0.7, +0.2] | +0.2 [-1.0, +1.4] |
| (any) | 4 | -0.7 [-3.0, +1.6] | -0.5 [-1.1, +0.1] | +0.3 [-1.6, +2.2] | +0.1 [-0.4, +0.6] | -0.0 [-1.1, +1.0] |
| (any) | 8 | -0.1 [-0.5, +0.2] | -0.1 [-0.4, +0.2] | +0.2 [-1.1, +1.6] | -0.0 [-0.3, +0.2] | -0.1 [-0.2, +0.0] |

**Breast cancer: duplicated anchor minus anchor, test accuracy (percentage points)**

| objective | members | 16 | 32 | 64 | full |
|---|---|---|---|---|---|
| (any) | 1 | -0.2 [-0.6, +0.1] | +0.1 [-0.2, +0.4] | +0.3 [-0.9, +1.6] | +0.5 [-0.8, +1.8] |
| (any) | 2 | -0.1 [-0.4, +0.1] | -0.2 [-0.6, +0.2] | +0.2 [-0.9, +1.3] | +0.5 [-0.8, +1.8] |
| (any) | 4 | -0.2 [-0.8, +0.3] | -0.1 [-0.6, +0.3] | +0.4 [-0.7, +1.4] | +0.5 [-0.3, +1.3] |
| (any) | 8 | +0.1 [-0.3, +0.6] | -0.2 [-0.6, +0.2] | -0.0 [-0.5, +0.4] | +0.5 [-0.3, +1.3] |

### Other comparisons (from summary.md)

- **HNC bank minus wide anchor.** No consistent difference at low labels on either dataset. At full labels on synthetic, residual banks tie the wide anchor (−0.9 to +0.6 points), while CKA and random banks lose to it (up to −5.1 points at 8 members).
- **PCA16 versions.** With dimension matched to the anchor, HNC banks are indistinguishable from the anchor at every budget on both datasets, and slightly worse than independent PCA16 banks at 16 to 32 labels on synthetic.
- **raw + HNC minus raw + anchor.** No gain at low labels; at full labels on synthetic, +2.4 to +4.6 points for residual and CKA banks at 4 and 8 members.
- **AUROC** follows accuracy: on synthetic, residual with 4 members gives −0.3, +0.0, −0.0, +0.4 and +8.7 points over the anchor at 16, 32, 64, 128 and full labels (only the full-label interval excludes zero), and against the independent ensemble −1.3, −1.3, −0.4, −0.6 and +2.5 points.

## Caveats

- **Pretraining is very short.** 300 Adam steps take about 0.4 s, so independent members are cheap and the wall-time comparison favours the independent ensemble. HNC cost per member does not grow with pretraining length, so the cost comparison could reverse with a properly trained anchor; this needs testing rather than assuming.
- **Low-label probes on synthetic are heavily regularised.** There, nested tuning picks small C for the banks at 16 to 64 labels (geometric mean about 0.2 to 2), which makes concatenated banks behave much like the anchor. That is the honest outcome of tuning, not a bug, but it explains why objectives look alike at low labels. At full labels the bank's chosen C reaches the top of the grid (1e3) on synthetic, so a wider grid may change full-label numbers slightly.
- **Scaling and PCA are fitted on the labelled rows only,** as the README requires. With 16 labels, PCA keeps at most 15 components. Fitting the scaler on unlabelled pool rows would be a legitimate, different protocol.
- **Breast cancer is underpowered:** 86 test rows mean one row is 1.2 points, and accuracy is already about 92% to 96%.
- **Only two datasets and one encoder size.** Results may differ on mixed-type tables (E3) and with better anchors.
- **Multiple comparisons.** About 120 cells per table family are tested without correction.
- Wall times are single-threaded, measured while 4 jobs ran in parallel on 4 cores.

## Notes for the README (for a later merge)

- `hnc_repr.evaluation.tuned_probe` provides nested-tuned probes (accuracy, AUROC, log loss) and `sample_label_budget` provides class-covering label draws. E2 and E5 were run before this merged and still use fixed C = 1; round 2 brief F2 sets the new default. (Collected into the README, "Running the experiments" and "Known pitfalls".)
- `python -m hnc_repr.experiments.h1_sweep` and `python -m hnc_repr.experiments.h1_report` reproduce this report.
