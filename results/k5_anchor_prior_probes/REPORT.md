# K5: anchor-centred readouts for low-label use

Brief: `plans/round3b-briefs.md`, section K5. Driver: `hnc_repr/experiments/anchor_prior_probes.py`. Readouts: `hnc_repr/readouts.py`. Generated tables: `tables.md`, `summary.json`; raw per-unit JSON in `raw/` (35 units).

## Question

Does the protocol v2 probe, which puts one tuned L2 penalty on the whole concatenated bank, hide low-label gains? If the anchor is treated as a prior and the members' anchor-residualised ("novel") parts get their own tuned penalty, does a bank beat the anchor at 16 to 256 labels, and does it beat the same readout applied to an independent ensemble and to a random-walk bank?

## Short answer

- **The anchor-centred readout fixes the readout, not the bank.** The two-penalty readout ([anchor, novel], novel weight tuned with the penalty by nested CV) removes most of the low-label loss that the standard probe suffers on high-drift banks (E2's 40-step banks, synthetic 16 labels: standard −2.8 points vs anchor, two-penalty +0.2) and adds +1.6 to +3.7 points over the standard probe at 16 to 64 labels on synthetic. At full labels it changes little (+0.2 to +0.8). It also neutralises pure-noise members (noisy anchor copies fall back to about the anchor).
- **Low-label gains over the anchor appear on synthetic only.** Small-anchor logdet bank (F2 setting): +1.6 [+0.5, +2.8] points at 16 labels and +3.7 [+2.1, +5.2] at 64. Strong-anchor residual bank (F3 setting): +1.1 [+0.2, +2.0] at 16 and +1.6 [+0.6, +2.5] at 64. On adult, digits, california-housing and breast-cancer there is no low-label gain (adult −0.7 [−1.2, −0.2] at 16; digits 0; california and breast-cancer intervals span zero widely). Pooled over the four F3 tables: −0.1 [−1.5, +1.3] at 16, −0.4 [−3.7, +2.8] at 64, +2.0 [−1.5, +5.6] at 256, +3.4 [−1.1, +7.8] at full.
- **Against fair controls under the same readout**, the synthetic HNC banks keep part of the gain: F2 logdet beats the independent ensemble by +1.6 [+0.1, +3.0] at 16 labels and the random bank by +2.0 [+0.4, +3.7] at 64; F3 residual beats independent by +1.2 [+0.2, +2.3] at 64. On the three real tables HNC ties both controls at low labels (pooled vs independent −0.8 [−4.1, +2.6] at 64).
- **"Never loses" does not hold at 16 labels.** With 16 labels the inner CV picks a nonzero novel weight about half the time, and that choice is noisy: two-penalty is below the anchor on adult (−0.7) and breast-cancer (−1.5 [−3.0, +0.0]). It falls back exactly to the anchor only where CV is impossible (digits, 10 classes in 16 labels).
- **The F2 and F3 banks are almost affine in the anchor.** Their novel blocks hold only 2 to 5 % of member variance on held-out probe rows (residual F3 adult 4.2 %, digits 1.7 %, california 1.8 %, synthetic 2.5 %; F2 synthetic 3.8 to 4.6 %). Independent anchors are not much further away (2 to 14 %). Only the 40-step loose banks are mostly non-affine (58 to 75 %), and that novelty is not useful (breast-cancer: two-penalty −0.2 at full labels; synthetic ties independent).
- **Recommendation:** use the two-penalty readout ([anchor, novel], one extra tuned weight) as the default for banks, instead of uniform concatenation; read the anchor alone below about 32 labels; never compress by PCA (−1 to −13 points at 16 to 64 labels). A single wider anchor remains the control to beat; only the small-anchor logdet bank on synthetic beats it (+2.9 [+1.3, +4.5] at 64 labels).

## Setup

- **Readouts** (`hnc_repr/readouts.py`):
  - `standard`: protocol v2 (`evaluation.tuned_probe`, total-variance scaling, C over 1e-2..1e5; regression `strong_anchor.tuned_ridge(clip=True)`) on [anchor, member 1..4].
  - `two_penalty`: blocks [anchor, novel]. Novel = each member minus its ridge prediction from the anchor (both standardised with unlabelled-row statistics), fitted on up to 2,000 unlabelled pretraining-partition rows, disjoint from probe rows. The anchor block is standardised and divided by sqrt(width); the novel block is only centred and divided by sqrt(width), so a near-zero residual stays near zero. The novel block's weight w ∈ {0, 0.25, 0.5, 1, 2, 4, 8} (equivalent to a separate penalty λ1 = λ0 / w²) is tuned jointly with C (classification, 5-fold log loss) or alpha (regression, leave-one-out). Ties go to the smallest w, so w = 0 is exactly the anchor probe (tested).
  - `three_block`: [anchor, raw, novel]; anchor and raw share one penalty (raw weight fixed at 1, to keep cost down), novel has its own. Compared with the same weighted transform on [anchor, raw].
  - Kernel form K0 + αK_novel: for linear kernels it equals `two_penalty` with w = sqrt(α) (tested in `tests/test_readouts.py`), so it was not run separately. RBF kernels were not tried.
  - `pca`: the bank standardised and compressed to the anchor's width (16) by PCA on unlabelled rows, then the standard probe. No distilled student.
- **Banks** (4 members, each steered against the anchor and earlier members, rebuilt with the original drivers' anchors, splits and corruption draws):
  - `f2`: F2 synthetic cell. Small anchor (`h2_pareto.Context`, width 64, embedding 16, 300 steps), 10 steps of 0.2, tolerance 1e-2. Banks: residual, logdet, random, and `residual_asbuilt`.
  - `e2_40`: E2's 40-step cell on synthetic and breast-cancer (the head-collapse case). Banks: residual, random, `residual_asbuilt`.
  - `f3`: F3 strong anchor (`pretrain_strong`, selected recipe), 20 steps of 0.1, tolerance 1e-3, on synthetic and the three tables where F3 found full-label gains (adult, digits, california-housing). Banks: residual, random. Logdet was dropped for time (F3 found it equivalent to residual).
  - **Solver:** `cg_steps=50`, damping 1e-2 for every steered and random bank. Mean CG relative residual is 0.00 to 0.01 everywhere except california-housing (0.21); all are under the 0.3 rule. A scout showed damping 1e-3 leaves the residual at 0.1 to 0.5 with 50 steps on the small anchor. `residual_asbuilt` keeps the round 1/2 solver (12 CG steps, damping 1e-3; mean residual 1.4 to 2.5, so unsolved) because that is where earlier gains were seen.
  - **Acceptance rule:** the default (`accept='objective'`); K5 studies the readout, not the walk.
- **Controls** on the same probe splits: anchor, raw, raw + anchor, duplicated anchor (5 copies), single wider anchor (embedding 80, same recipe), independent ensemble (anchor + 4 anchors with seeds `seed + 100 + i`), noisy anchor copies (`controls.noisy_copies`, scale = the residual bank's mean relative embedding change), and a soft-null-space random-walk bank (`controls.random_bank`).
  - **Random bank, drift-matched:** at the steered step size a random walk barely moves (relative embedding change 0.05 after 40 steps on breast-cancer, against 1.5 to 2 for residual steering). Each random walk therefore takes steps 10 times larger, for up to twice as many steps, and stops when its held-out teacher MSE reaches the residual bank's mean. Achieved drift matched within about 10 % everywhere (for example adult 2.1e-3 vs 2.4e-3; breast-cancer 2.3e-2 vs 2.2e-2). Even at matched drift, random members change the embedding 3 to 9 times less than residual members.
- **Probe protocol:** probe pool = probe-train + probe-test partitions (capped at 4,000 rows by a seeded subsample on adult and california-housing), 10 stratified 50/50 resplits per seed; budgets 16, 64, 256 (class-covering subsets of the train half; two rows per class where the budget allows, else one) and full. Breast-cancer has 85 training rows, so no 256 budget.
- Seeds 0 to 4. Differences are paired per seed (mean over resplits), with 95 % t-intervals over seeds. The F3 pool is the mean of the four per-table means with a t-interval across tables.
- Cost: 35 units, about 1 h 50 min on 4 cores (adult about 13 min per unit, most of it probes).

## Results

### Novel components: how much of each bank is not an affine function of the anchor

Fraction of member variance (standardised member features, probe rows, map fitted on unlabelled rows) left after the anchor's ridge prediction; mean over members and seeds. Also relative embedding change ‖Z_member − Z_anchor‖ / ‖Z_anchor‖.

| setting / table | residual | logdet | random (matched drift) | independent | residual, old solver |
|---|---|---|---|---|---|
| f2 / synthetic | 0.046 (0.24) | 0.038 (0.25) | 0.019 (0.23) | 0.097 (1.43) | 0.045 (0.24) |
| e2_40 / synthetic | 0.751 (3.19) | – | 0.049 (0.37) | 0.097 (1.43) | 0.768 (3.03) |
| e2_40 / breast-cancer | 0.581 (1.69) | – | 0.018 (0.27) | 0.018 (1.42) | 0.571 (1.55) |
| f3 / synthetic | 0.025 (0.22) | – | 0.004 (0.09) | 0.046 (1.39) | – |
| f3 / adult | 0.042 (0.20) | – | 0.002 (0.06) | 0.122 (1.43) | – |
| f3 / digits | 0.017 (0.14) | – | 0.002 (0.05) | 0.136 (1.42) | – |
| f3 / california-housing | 0.018 (0.16) | – | 0.001 (0.05) | 0.022 (1.40) | – |

At the F2 and F3 settings the members are 95 to 98 % affine in the anchor (as K1's scratch audit predicted), and independently trained anchors are 86 to 98 % affine in it too: on these tables most of what any encoder learns is a linear transform of what the anchor learned. Only the 40-step loose walks produce mostly non-affine members.

### Low labels: bank minus anchor (points)

Two-penalty bank minus the anchor (same weighted transform, so w = 0 reproduces it exactly); the standard probe in brackets for comparison.

| setting / table / bank | 16 labels | 64 labels | 256 labels | full |
|---|---|---|---|---|
| f2 / synthetic / residual | +0.3 [−0.2, +0.7] (std −0.5) | +2.5 [−0.1, +5.0] (std +0.7) | +5.3 [+2.9, +7.6] | +7.7 [+5.7, +9.6] |
| f2 / synthetic / logdet | **+1.6 [+0.5, +2.8]** (std −0.8) | **+3.7 [+2.1, +5.2]** (std −0.1) | +6.4 [+4.6, +8.2] | +8.2 [+6.5, +9.9] |
| f2 / synthetic / random | +0.6 [−0.6, +1.7] | +1.6 [−0.2, +3.5] | +3.4 [+2.2, +4.7] | +5.3 [+3.7, +6.9] |
| f2 / synthetic / independent | +0.0 [−1.4, +1.5] | +1.2 [−1.6, +3.9] | +3.6 [+2.9, +4.2] | +5.0 [+4.2, +5.9] |
| e2_40 / synthetic / residual | +0.2 [−1.3, +1.7] (std −2.8) | +1.1 [−1.0, +3.2] (std −1.4) | +3.7 [+0.8, +6.7] | +5.7 [+4.0, +7.4] |
| e2_40 / breast-cancer / residual | −1.5 [−3.0, +0.0] (std −3.8) | −0.2 [−0.9, +0.6] (std −0.9) | – | −0.2 [−1.1, +0.6] |
| f3 / synthetic / residual | **+1.1 [+0.2, +2.0]** (std +0.5) | **+1.6 [+0.6, +2.5]** (std −0.1) | +5.2 [+4.0, +6.4] | +6.8 [+5.0, +8.6] |
| f3 / adult / residual | −0.7 [−1.2, −0.2] (std +0.0) | −0.2 [−0.6, +0.2] | +0.3 [−0.2, +0.7] | +1.3 [+0.7, +1.9] |
| f3 / digits / residual | +0.0 (fallback) | +0.1 [−0.6, +0.9] | +0.7 [+0.1, +1.3] | +0.8 [+0.3, +1.3] |
| f3 / california-housing / residual (R²) | −0.8 [−7.3, +5.6] | −3.3 [−10.2, +3.7] | +2.0 [+0.0, +3.9] | +4.6 [+3.2, +5.9] |
| f3 pooled (4 tables; ↑/↓ tables) | −0.1 [−1.5, +1.3] (1/1) | −0.4 [−3.7, +2.8] (1/0) | +2.0 [−1.5, +5.6] (3/0) | +3.4 [−1.1, +7.8] (4/0) |

Anchor scores for scale: synthetic 59.8 / 67.2 / 71.8 / 72.6 (small anchor) and 59.3 / 66.9 / 71.3 / 72.3 (strong); adult 76.4 / 80.0 / 82.1 / 83.2; digits 70.0 / 87.3 / 93.7 / 93.8; california R² 0.24 / 0.58 / 0.66 / 0.68; breast-cancer 91.1 / 94.9 / – / 95.3.

### Is the gain from the bank or from moving at all? Same readout on every bank (two-penalty, points)

| setting / table / bank | vs independent, 16 / 64 | vs random, 16 / 64 | vs noisy copies, 64 | vs wider anchor, 64 | vs independent, full |
|---|---|---|---|---|---|
| f2 / synthetic / logdet | +1.6 [+0.1, +3.0] / +2.5 [−0.3, +5.4] | +1.0 [−0.2, +2.2] / +2.0 [+0.4, +3.7] | +3.9 [+2.1, +5.6] | +2.9 [+1.3, +4.5] | +3.2 [+1.0, +5.3] |
| f2 / synthetic / residual | +0.2 / +1.3 [−3.2, +5.9] | −0.3 / +0.8 [−1.8, +3.5] | +2.7 [−0.2, +5.5] | +1.7 [−1.1, +4.5] | +2.6 [+0.2, +5.0] |
| f3 / synthetic / residual | +0.8 [−0.6, +2.3] / +1.2 [+0.2, +2.3] | +0.9 [−0.3, +2.1] / +0.3 [−1.0, +1.7] | +2.1 [+0.9, +3.4] | −0.4 [−2.4, +1.7] | +2.3 [+0.9, +3.7] |
| f3 / adult / residual | −0.1 / −0.1 | −0.7 [−1.1, −0.3] / −0.1 | +0.3 [−0.1, +0.8] | −0.4 [−0.9, +0.1] | +0.6 [+0.2, +1.0] |
| f3 / digits / residual | 0 / −0.4 [−1.1, +0.3] | 0 / −0.4 [−1.0, +0.2] | +0.3 [−0.6, +1.2] | −1.6 [−2.4, −0.9] | −0.1 [−0.9, +0.7] |
| f3 / california / residual | −2.5 / −3.8 (wide intervals) | −2.0 / −2.6 (wide) | −0.4 | −5.1 [−13.2, +3.0] | −0.7 [−2.1, +0.7] |
| e2_40 / synthetic / residual | +0.2 / −0.0 [−4.5, +4.4] | −0.0 / +0.4 [−1.6, +2.4] | +1.5 [−0.6, +3.6] | +0.3 [−2.3, +3.0] | +0.7 [−0.8, +2.2] |
| e2_40 / breast-cancer / residual | −1.1 / +0.1 | −1.0 / −0.0 | −0.3 | −0.2 | +0.1 |

### Does anchor-centring beat uniform concatenation on the same bank? (two-penalty minus standard, points)

| setting / table / bank | 16 | 64 | 256 | full |
|---|---|---|---|---|
| f2 / synthetic / logdet | +2.4 [+1.2, +3.6] | +3.7 [+3.1, +4.4] | +0.7 [−0.2, +1.5] | +0.4 [−0.2, +1.0] |
| f2 / synthetic / residual | +0.8 [−0.3, +1.8] | +1.8 [−0.5, +4.2] | +0.6 [−0.9, +2.0] | +0.3 [−0.3, +0.9] |
| e2_40 / synthetic / residual | +3.0 [+0.6, +5.5] | +2.5 [+0.5, +4.5] | +0.2 | +0.2 |
| e2_40 / synthetic / residual, old solver | +3.6 [+2.2, +5.0] | +3.2 [+2.4, +4.0] | +0.7 | +0.1 |
| e2_40 / breast-cancer / residual | +2.4 [−0.6, +5.3] | +0.8 [+0.1, +1.5] | – | +0.3 |
| f3 / synthetic / residual | +0.5 [−0.7, +1.8] | +1.6 [+0.7, +2.6] | +1.3 [+0.8, +1.9] | +0.3 [−0.2, +0.8] |
| f3 / adult / residual | −0.7 [−1.3, −0.1] | +0.2 | +0.1 | +0.3 |
| f3 / digits / residual | −0.0 | +0.2 | +0.6 [+0.1, +1.0] | +0.6 [+0.2, +1.1] |
| f3 / california / residual | −3.2 [−9.0, +2.5] | −2.4 [−10.3, +5.6] | +0.9 | +0.8 [+0.1, +1.6] |
| f3 / independent (adult, digits) | −1.6 / −2.5 at 16 | −0.3 / −0.9 | −0.3 / −0.2 | −0.2 / −0.3 |

The anchor-centred readout helps steered banks most where members carry large output-invisible movement (40-step banks) and on synthetic at 16 to 64 labels. It **hurts the independent ensemble** at 16 labels (adult −1.6, digits −2.5): independent anchors are informative in their own right, and shrinking them towards the anchor throws that away. Uniform concatenation is the better readout for an independent ensemble at very low labels.

### Other readouts

- **Three-block [anchor, raw, novel]** vs the same transform on [anchor, raw]: gains on synthetic (+1.8 to +3.3 at 64 labels for the F2 and F3 banks, +0.4 to +0.8 for the 40-step banks; +2.9 to +4.8 at full), +0.5 on adult at full, about 0 elsewhere; at 16 labels −0.5 on adult. It never beats two-penalty on the bank by much, and synthetic's raw + anchor is the stronger base (F3 found this too).
- **PCA compression to the anchor width** loses at low labels on every table and bank (−3 to −6 points at 16 labels on classification, −12 to −13 on breast-cancer, −10 to −20 on california R²) and is at most neutral at full labels. Unsupervised compression keeps the high-variance (anchor-like) directions and drops the small novel ones that carry the gains.
- **Noisy anchor copies:** where they are large (matched to the 40-step banks), the standard probe loses 2.5 to 4.9 points to the anchor; two-penalty cuts that to 0.0 to 1.0 points. Where they are small (F2, F3 scale), both readouts lose 0 to 1 point, but two-penalty loses slightly more at 16 to 64 labels (−0.2 to −0.8; california −3), the cost of tuning an extra weight on a few labels. The guard against useless members mostly works, but it is not free.
- **Share of fits choosing a nonzero novel weight** (residual banks): about 0.5 at 16 labels, 0.55 to 0.85 at 64, 0.7 to 1.0 at 256 and 0.96 to 1.0 at full. At 16 labels the choice is close to a coin flip, which is why the readout can lose to the anchor there.

## Verdict

- **Hypothesis "matches the anchor at low labels (never loses)":** not supported at 16 labels (adult −0.7, breast-cancer −1.5); supported at 64 labels and above, where the worst case is −0.2 to −0.4 with intervals across zero, except california (noisy, −3.3 with an interval of ±7).
- **Hypothesis "keeps the full-label gains":** supported. Two-penalty matches or slightly beats the standard probe at full labels on every steered bank (+0.2 to +0.8).
- **Hypothesis "low-label gains only where the bank carries information the anchor lacks":** supported in the sense that the only low-label gains are on synthetic, the one table where every earlier round also found bank information (F2, F3), and there the HNC banks beat drift-matched random and independent banks under the same readout by +1 to +2.5 points at 16 to 64 labels (some intervals touch zero). On the three real tables there is no low-label gain over the anchor or over fair controls.
- **Mechanism:** uniform regularisation was partly responsible for the low-label losses of high-drift banks (two-penalty recovers +2.4 to +3.6 points over standard at 16 labels on E2's 40-step banks), but not for the absence of low-label gains on real tables. There the banks are 95 to 98 % affine in the anchor (novel variance 2 to 5 %), so there is little for any readout to find.

## Caveats

- One synthetic generator carries every positive result. It has a known nonlinear target (x0·x1 + sin x2) that a 16-dimensional anchor represents poorly, so any extra coordinate helps; the wider anchor is beaten only by the small-anchor logdet bank.
- The random bank needed 10-times larger steps to reach the steered banks' drift, and even then moves the embedding 3 to 9 times less. "Matched drift" is matched function damage, not matched representation change.
- The weight grid is coarse (7 values) and three-block fixes the raw weight at 1. Finer grids would raise the selection noise at 16 labels, not lower it.
- Adult and california-housing probe pools were subsampled to 4,000 rows (2,000 training rows at "full"), so their full-label numbers are not comparable with F3's.
- California-housing at 16 labels gives R² intervals of ±5 to ±30 points; read only the 256 and full columns there.
- `residual_asbuilt` (unsolved CG) behaves like the converged residual bank under every readout (differences within about 1.5 points), consistent with F1's finding that the old solver's gains came from similar-sized movements.
- K5 used the default objective-based acceptance rule; K4 owns the acceptance-rule comparison.

## Notes for the README

- `hnc_repr/readouts.py`: anchor-centred readouts. `novel_components(anchor_unlabelled, members_unlabelled, anchor_rows, members_rows)` gives anchor-residualised member blocks fitted on unlabelled rows, plus each member's unexplained variance fraction (a quick label-free affine-equivalence check). `two_penalty(...)` and `three_block(...)` tune a separate weight (penalty) for the novel block jointly with the global penalty; `weighted_probe` is the general form; `pca_compress` is the distillation baseline.
- Recommended bank readout: `two_penalty` with the anchor as the reference block; at 16 labels or fewer, read the anchor alone. Do not use PCA compression. Do not apply two-penalty to independent ensembles at very low labels (it shrinks informative members).
- K5 finding: the only low-label bank gain is on synthetic (+1.1 to +3.7 points at 16 to 64 labels over the anchor, +1 to +2.5 over independent and random banks under the same readout). On adult, digits and california-housing, F3-style banks are 95 to 98 % affine in the anchor and give no low-label gain under any readout.
- `controls.random_bank` and `controls.noisy_copies` (from the stopped G1 branch) are now tested. A soft-null-space random walk at the steered step size barely moves; match it by drift with larger steps and `target_drift`.
