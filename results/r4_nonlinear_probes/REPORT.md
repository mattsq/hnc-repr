# Round 4: nonlinear probes of HNC bank members

Round 4, direction 3 of the synthesis report ("Nonlinear readouts of members"). Branch `claude/project-thread-i0vkc1`.

## Question

K1 and K4 found that, once affine equivalence is broken, HNC members are largely nonlinear reparametrisations of the anchor, which a linear probe cannot use. Does a nonlinear probe (RBF kernel ridge, an anchor-centred kernel, or a small MLP) find value in HNC members that linear probes miss, compared with the anchor alone, a duplicated anchor, an independent ensemble, a random-direction walk at matched drift, a single wider anchor and the untrained encoder?

## Short answer

**No.** Across 3 tables, 3 seeds and 4 probe families, no steered HNC bank beats the anchor, the independent ensemble or the drift-matched random walk, at full labels or at 64 labels. Nonlinear probes make the steered banks look *worse* relative to the anchor than the linear probe does, and the anchor-centred kernel, which may down-weight members, switches HNC members off in most resplits while it gives random-walk and independent members the largest weight on the grid.

- **Pooled over tables, residual banks of 4 against the independent ensemble** (points, mean of table means ± 95 % interval across the 3 tables): linear −1.6 ± 3.0, kernel −1.4 ± 2.4, anchor-centred kernel −0.5 ± 0.5, MLP −1.2 ± 2.9 at full labels; −2.4, −2.6, −0.7 and −2.1 at 64 labels. Against the random walk: −1.1, −1.2, −0.3 and −1.0 at full labels. Long walks (80 steps, 2 members) are no better: −1.3 to −1.9 against the independent ensemble at full labels.
- **Against the anchor alone**, residual banks are +0.1 ± 0.2 under the linear probe but −0.9 ± 2.3 (kernel) and −0.6 ± 2.1 (MLP) under nonlinear probes. The anchor-centred kernel brings them back to a tie (−0.0 ± 0.1) by choosing a member weight of 0 in 63 of 90 full-label resplits (long walks: 73 of 90). For random-walk and independent banks it chooses the maximum weight (4) in 61 to 62 of 90.
- **Random-walk and independent banks gain a little under every probe** (+0.2 to +0.6 points over the anchor at full labels with nonlinear probes) and tie each other and the wider anchor, as in K3. That is ensemble averaging of near-copies, not new information.
- **Nonlinear probes mostly remove the anchor's own advantage on synthetic**: an MLP on raw columns (89.0 %) matches the MLP on the anchor (88.5 %), and RBF kernel ridge gives 85.7 % on both. On california-housing the anchor keeps a lead under nonlinear probes (+4.8 to +6.0 R² points at full labels). On adult every probe and feature set is within about 1 point.

The members are far from the anchor: steered members' last tap has affine R² 0.51 to 0.82 and kernel R² 0.72 to 0.90 against the anchor, and long-walk members 0.06 to 0.56 and 0.49 to 0.86, against 0.90 to 0.94 and 0.95 to 0.97 for independently pretrained anchors. So the steered walks do create representation that no probe of the anchor can reconstruct, but that part carries no label information that any probe here can use, at either label budget. Nonlinear readouts are not the missing piece; the conclusion of K3 and K5 (label-free steering produces task-irrelevant novelty) holds under nonlinear probes.

## Setup

### Anchor, banks and controls (`python -m hnc_repr.experiments.nonlinear_probes features`)

K3's stage 1 weights are not in git, so the driver rebuilds K3 stage 2's setting for the wide VIME anchor (pretraining and walks are seeded; the members are new walks, not K3's exact ones).

- **Tables and seeds:** synthetic, adult (6,000-row manifest subsample), california-housing; seeds 0 to 2 (scouting, as in K3 stage 2). Probe pools: 1,200, 1,800 and 1,800 rows.
- **Anchor:** `ssl_anchors.SSLEncoder`, VIME objective, 4 pre-norm residual blocks of width 256, learning rate 3e-4 (K3 stage 1 selection), up to 10,000 steps with SSL validation early stopping. Probed at the last tap (256 columns), where steering acts and members move most; `anchor_all` is the anchor's 4 taps concatenated.
- **Residual banks** (`residual_4`, `residual_2` = its first 2 members): K3 stage 2 walks: 20 steps of 0.2 per member from the anchor, residual novelty on the last tap against all previous members, `accept='drift'`, CG 30, drift tolerance 2 % of the held-out output variance, 512 steering rows plus a frozen corrupted copy. Damping 1e-2, except california-housing at 0.1, where K3 found 1e-2 does not converge. Mean CG relative residual 0.03 to 0.08.
- **Long walks** (`long_2`): 2 members of 80 steps with the same settings, the most nonlinear members available at this budget (K4 found probe gain peaks near step 25, so 80 steps tests the far end without K4's full cost).
- **Random-walk control** (`random_4`): the same walk with a random direction each step, starting step size 10 and cut back by the same drift tolerance. Held-out drift 0.059 to 0.064 of the output variance, against 0.048 to 0.067 for residual walks (long walks 0.082 to 0.090).
- **Other controls:** `duplicate_4` (the anchor 5 times), `independent_4` (anchor + 4 anchors pretrained from seeds 100+), `wide` (one width-512 VIME anchor), `random_encoder` (the untrained encoder of the same architecture), `raw` (encoded columns).

### Probes (`python -m hnc_repr.experiments.nonlinear_probes probe`; `hnc_repr/nonlinear_probes.py`)

All probes use K3's paired protocol v2 splits (`strong_anchor.Prober`: the probe pool split 50/50 ten times; full labels = the whole train half, 64 labels = 64 class-covering rows of it). Every hyperparameter is chosen by inner K-fold cross-validation on the labelled rows only (5 folds at full labels, 3 at 64 labels, stratified for classification), selecting on mean squared error of the targets (centred one-hot or standardised), which is smoother than accuracy at 64 labels.

- `linear`: the protocol v2 probe (tuned logistic, or clipped tuned ridge for regression), as in K3 and K5.
- `kernel`: RBF kernel ridge on the total-variance-scaled concatenation of blocks; bandwidth = multiplier in {0.03, 0.1, 0.3, 1, 3, 10} of 1 / median squared distance, penalty in {1e-4 … 10}. Classification regresses centred one-hot targets and predicts the arg max. Exactly invariant to block duplication (tested), so `duplicate_4` equals `anchor`.
- `kernel_anchor`: the kernel analogue of K5's anchor-centred readout: `(K_anchor + w · mean_m K_member_m) / (1 + w)`, each block with its own median bandwidth, `w` in {0, 0.5, 1, 2, 4} tuned with the bandwidth and penalty. `w = 0` is the anchor alone, so the probe can switch members off. Only defined for multi-block sets; single-block rows in the tables repeat the `kernel` score.
- `mlp`: one hidden layer of 64 ReLU units, full-batch Adam (learning rate 3e-3), L2 penalty in {1e-4, 1e-3, 1e-2, 1e-1} and epoch count in {10, 25, 50, 100, 200, 400} chosen jointly; inputs standardised with total input variance matched to one 256-column block and test rows clipped to the training range. Not duplication-invariant, hence the `duplicate_4` control (MLP `duplicate_4` − `anchor`: +0.1 full, +0.8 at 64 labels on synthetic).

Intervals are 95 % t-intervals over 3 seeds of paired per-seed differences (pooled rows: across the 3 table means). No multiple-comparison correction; with 3 seeds, isolated significant cells should be read as noise.

## Results

Full tables are in [tables.md](tables.md); every interval is in [summary.json](summary.json); raw per-seed scores and the chosen hyperparameters of every resplit are in `raw/`.

### Scores, full labels (mean over 3 seeds; accuracy % or R² × 100)

| table | probe | raw | anchor | anchor all taps | residual_4 | long_2 | random_4 | independent_4 | wide | untrained |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | linear | 76.7 | 82.9 | 84.0 | 82.9 | 82.4 | 85.0 | 85.6 | 84.0 | 81.8 |
| synthetic | kernel | 85.7 | 85.7 | 86.2 | 83.8 | 83.4 | 86.2 | 86.1 | 85.9 | 84.7 |
| synthetic | kernel_anchor | — | 85.7 | — | 85.6 | 85.5 | 86.2 | 86.1 | — | — |
| synthetic | mlp | 89.0 | 88.5 | 89.2 | 86.9 | 87.3 | 89.2 | 89.3 | 89.3 | 88.8 |
| adult | linear | 83.4 | 83.7 | 84.3 | 83.8 | 83.5 | 83.8 | 84.2 | 83.7 | 84.1 |
| adult | kernel | 83.2 | 83.9 | 84.1 | 83.8 | 83.6 | 83.9 | 84.2 | 83.8 | 84.3 |
| adult | mlp | 83.1 | 83.5 | 83.7 | 83.6 | 83.3 | 83.6 | 83.6 | 83.4 | 83.9 |
| california-housing | linear | 66.9 | 77.2 | 78.1 | 77.4 | 77.1 | 78.6 | 78.9 | 78.4 | 75.2 |
| california-housing | kernel | 74.0 | 78.8 | 78.9 | 78.0 | 77.9 | 79.1 | 79.4 | 79.7 | 75.9 |
| california-housing | kernel_anchor | — | 78.8 | — | 78.7 | 78.6 | 79.0 | 79.4 | — | — |
| california-housing | mlp | 72.1 | 78.1 | 78.4 | 77.7 | 77.4 | 78.6 | 79.0 | 79.1 | 75.7 |

### Pooled over the 3 tables: bank minus control (points, ± 95 % interval across tables)

| labels | probe | bank | − anchor | − independent_4 | − random_4 | − wide | − anchor all taps |
|---|---|---|---|---|---|---|---|
| full | linear | residual_4 | +0.1 ± 0.2 | −1.6 ± 3.0 | −1.1 ± 2.7 | −0.7 ± 1.7 | −0.8 ± 0.8 |
| full | kernel | residual_4 | −0.9 ± 2.3 | −1.4 ± 2.4 | −1.2 ± 3.0 | −1.3 ± 2.8 | −1.2 ± 2.7 |
| full | kernel_anchor | residual_4 | −0.0 ± 0.1 | −0.5 ± 0.5 | −0.3 ± 0.8 | −0.4 ± 1.4 | −0.3 ± 0.6 |
| full | mlp | residual_4 | −0.6 ± 2.1 | −1.2 ± 2.9 | −1.0 ± 2.8 | −1.2 ± 3.3 | −1.0 ± 2.8 |
| full | kernel | long_2 | −1.2 ± 2.6 | −1.6 ± 2.6 | −1.4 ± 3.3 | −1.5 ± 3.0 | −1.4 ± 3.0 |
| full | mlp | long_2 | −0.7 ± 1.2 | −1.3 ± 2.2 | −1.1 ± 1.9 | −1.3 ± 2.5 | −1.1 ± 1.8 |
| full | kernel | random_4 | +0.3 ± 0.7 | −0.2 ± 0.7 | — | −0.1 ± 1.3 | +0.0 ± 0.6 |
| full | mlp | independent_4 | +0.6 ± 1.0 | — | +0.2 ± 0.6 | +0.0 ± 0.4 | +0.2 ± 0.9 |
| 64 | linear | residual_4 | −1.0 ± 1.0 | −2.4 ± 4.8 | −2.0 ± 3.0 | −1.0 ± 1.8 | −1.9 ± 2.1 |
| 64 | kernel | residual_4 | −1.6 ± 3.4 | −2.6 ± 4.9 | −2.1 ± 4.3 | −2.6 ± 5.6 | −2.6 ± 4.0 |
| 64 | kernel_anchor | residual_4 | −0.1 ± 0.3 | −0.7 ± 1.0 | −0.4 ± 1.3 | −1.1 ± 2.3 | −1.1 ± 0.7 |
| 64 | mlp | residual_4 | −1.4 ± 3.1 | −2.1 ± 4.5 | −2.0 ± 3.8 | −2.3 ± 5.7 | −2.4 ± 4.1 |
| 64 | kernel | long_2 | −1.6 ± 3.1 | −2.6 ± 4.1 | −2.1 ± 4.1 | −2.6 ± 4.6 | −2.6 ± 3.4 |
| 64 | mlp | long_2 | −1.5 ± 2.4 | −2.3 ± 3.8 | −2.1 ± 3.9 | −2.4 ± 4.5 | −2.6 ± 3.4 |

The per-table intervals tell the same story: of the 36 (table, nonlinear probe, label budget, steered bank) cells, none has an interval above zero against the anchor, the independent ensemble or the random walk; 9, 23 and 16 respectively are below zero.

### What the anchor-centred kernel chooses (member weight `w`, counts over 90 resplits = 3 tables × 3 seeds × 10)

| bank | labels | w = 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| residual_4 | full | 63 | 13 | 7 | 3 | 4 |
| residual_4 | 64 | 57 | 11 | 4 | 4 | 14 |
| long_2 | full | 73 | 17 | 0 | 0 | 0 |
| long_2 | 64 | 64 | 12 | 8 | 1 | 5 |
| random_4 | full | 2 | 7 | 8 | 11 | 62 |
| random_4 | 64 | 27 | 2 | 4 | 2 | 55 |
| independent_4 | full | 0 | 1 | 6 | 22 | 61 |
| independent_4 | 64 | 31 | 2 | 5 | 6 | 46 |

Inner cross-validation, which sees no test rows, judges the steered members harmful or useless and the random-walk and independent members useful. That is the clearest single sign that the steered novelty is task-irrelevant rather than invisible to linear probes.

### Nonlinear minus linear probe on the same features (full labels)

| table | probe | raw | anchor | residual_4 | long_2 | random_4 | independent_4 |
|---|---|---|---|---|---|---|---|
| synthetic | kernel | +9.0 ± 3.5 | +2.8 ± 4.2 | +0.9 ± 2.1 | +1.0 ± 3.6 | +1.2 ± 2.2 | +0.4 ± 1.2 |
| synthetic | mlp | +12.3 ± 3.6 | +5.6 ± 2.5 | +4.1 ± 2.3 | +4.9 ± 2.8 | +4.2 ± 1.8 | +3.6 ± 1.1 |
| adult | mlp | −0.3 ± 0.8 | −0.2 ± 0.4 | −0.1 ± 1.1 | −0.3 ± 0.8 | −0.2 ± 1.1 | −0.6 ± 1.0 |
| california-housing | kernel | +7.1 ± 1.6 | +1.5 ± 0.9 | +0.6 ± 0.5 | +0.7 ± 0.5 | +0.5 ± 0.3 | +0.5 ± 0.1 |
| california-housing | mlp | +5.2 ± 1.8 | +0.9 ± 1.1 | +0.3 ± 0.9 | +0.3 ± 0.7 | +0.0 ± 0.6 | +0.1 ± 0.7 |

Nonlinear probes help raw columns most, the anchor next, and the banks least. If members were nonlinear re-encodings of useful anchor information, the bank should gain at least as much from a nonlinear probe as the anchor does; it gains less. At 64 labels nonlinear probes help on synthetic (+1.5 to +2.8 on the anchor) and hurt or tie on adult and california-housing (all tables in `tables.md`).

### Member geometry (last tap, probe-pool rows, out of sample; mean over seeds and members)

| table | bank | held-out drift / output var. | affine R² on anchor | kernel R² on anchor | CG rel. residual | wall time per member (s) |
|---|---|---|---|---|---|---|
| synthetic | residual (20 steps) | 0.048 | 0.555 | 0.756 | 0.033 | 70 |
| synthetic | long (80 steps) | 0.085 | 0.064 | 0.488 | 0.115 | 368 |
| synthetic | random walk | 0.064 | 0.900 | 0.945 | 0.014 | 75 |
| synthetic | independent | — | 0.900 | 0.954 | — | 32 |
| adult | residual | 0.067 | 0.818 | 0.897 | 0.076 | 90 |
| adult | long | 0.090 | 0.564 | 0.857 | 0.087 | 448 |
| adult | random walk | 0.059 | 0.971 | 0.983 | 0.017 | 107 |
| adult | independent | — | 0.904 | 0.953 | — | 83 |
| california-housing | residual | 0.066 | 0.511 | 0.715 | 0.069 | 93 |
| california-housing | long | 0.082 | 0.225 | 0.526 | 0.111 | 509 |
| california-housing | random walk | 0.062 | 0.955 | 0.971 | 0.007 | 99 |
| california-housing | independent | — | 0.942 | 0.965 | — | 79 |

Affine and kernel R² are fitted on a random half of the probe pool and scored on the other half (`projection_audit.kernel_r2`, `ssl_anchors.affine_r2`). With 600 to 900 fitting rows for a 256-to-256 map they are conservative, so compare rows with each other (independent anchors are the reference) rather than with K1's numbers. In this setting the steered members are not mostly nonlinear remaps of the anchor: a quarter to a half of their last-tap variance cannot be predicted from the anchor by either map. That part is exactly what the probes ignore or are hurt by.

## Interpretation

1. **Nonlinear readouts do not rescue label-free HNC banks.** The question was whether linear probes were hiding value. They were not: kernel and MLP probes rank the steered banks at or below the anchor, independent ensemble and random walk at both label budgets, on all three tables.
2. **The steered novelty is real but task-irrelevant.** Steered and long-walk members move far from the anchor (affine R² down to 0.06), further than independent anchors, yet cross-validation down-weights them to zero. The residual objective rewards any direction the anchor does not span; on these tables and anchors, those directions are not where the labels live.
3. **The anchor's advantage over raw is partly nonlinearity a probe can supply itself.** On synthetic, an MLP on the 20 raw columns matches the VIME anchor's last tap. Any future "bank beats anchor" claim on synthetic should also beat a nonlinear probe on raw columns. California-housing is the table where the anchor holds a real lead under every probe.
4. **Nothing here changes the round 3b recommendation.** The remaining promising direction is label-guided steering (direction 1), where K2's readout steering worked; label-free objectives would need to be screened in K2's world first (direction 2).

## Caveats

- 3 tables and 3 seeds (scouting scale, like K3 stage 2); no multiple-comparison correction. The conclusion rests on consistency across tables, probes and controls, not on any single interval.
- One probe architecture per family (RBF kernel, one-hidden-layer MLP of 64 units) with small grids. A probe that searched over member subsets or used attention over blocks was not tried. The anchor-centred kernel is the closest test of "use the members only if they help", and it declines them.
- The banks are rebuilt, not K3's exact members (K3 stage 1 weights are not in git), with K3's settings and damping 0.1 on california-housing. Walk diagnostics (drift, CG residual, affine R²) are close to K3's reported values.
- Last tap only. K3 found the same pattern at every tap with linear probes; nonlinear probes at earlier taps were not run.
- Cost: a 20-step HNC member took 1.1 to 2.2 times an independent pretraining run of the anchor (long-walk members 5.4 to 11.5 times), so even a tie would not be a cost win at this size.

## Reproduce

```
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.nonlinear_probes features --workers 4   # about 1.5 h on 4 cores
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.nonlinear_probes probe --workers 4      # about 2 h; MLP is the slowest family
python -m hnc_repr.experiments.nonlinear_probes analyze
```

Per-member walk logs (drift, CG residual, affine and kernel R², wall time) are copied to `members/`. Both stages are resumable per unit (features per table and seed in `runs/r4_nonlinear_probes/features`, git-ignored; probe results per table, seed and family in `results/r4_nonlinear_probes/raw`).

## Code added

- `hnc_repr/nonlinear_probes.py` (new): `kernel_probe`, `anchor_kernel_probe`, `mlp_probe`, with nested hyperparameter selection.
- `hnc_repr/experiments/nonlinear_probes.py` (new): `features`, `probe`, `analyze`.
- `tests/test_nonlinear_probes.py` (new): 7 tests (duplication invariance of the kernel probe, anchor-centred kernel reducing to the anchor kernel at weight 0 and with duplicated members, nonlinear targets learnt, regression paths, 64-label classification, feature-set layout).
