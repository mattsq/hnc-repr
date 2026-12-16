# R5: anchor discard test

**Question.** Round 4 ended with the same pattern three times: whatever HNC steering recovered, concatenating the raw columns or the anchor's own first layer to the anchor recovered as much or more, for free (PR #21). Before any further label-free walk, we asked the prior question directly: **does the anchor discard label-relevant information that is still present in its inputs?** If it does not, a walk that preserves the anchor's function has nothing in the inputs to recover. If it does, the gap tells us where HNC steering could in principle help and how large the gain could be.

## Answer

**On the real tables, the strong anchors discard almost nothing. Where something is discarded, any featurisation of the raw columns recovers it, including an untrained random encoder.**

1. **Positive control works.** In K2's latent-factor world, the supervised source anchor discards s2, s3 and s4 by design. On s2, s3 and s4, adding the raw columns or its first layer recovers +63 to +97 points at 64 labels and +6 to +72 at full labels, under every probe. The test detects a real discard when one exists.
2. **The wide VIME anchor (K3 stage 2) discards nothing measurable** at 64 or full labels on all six tables (anchor + raw minus anchor within about ±1 point under linear, kernel and MLP probes). The same holds for the K2 world's self-supervised VIME anchor, except for the nonlinear interaction s2·s3 at 64 labels.
3. **The K3 VICReg anchor and the small round 1–2 anchor do discard information**, mostly on regression tables at 16 and 64 labels (VICReg on california-housing, abalone and diamonds: up to +26 points at 16 labels) and, for the small anchor, at full labels too (+3 to +11 points on synthetic, digits, abalone, california-housing and diamonds). But this mostly repairs anchors that are worse than raw columns or than the wide VIME anchor. Over the **best** of the three anchors, adding inputs gains at most about +2 points at 64 or full labels (one exception: +3.3 on abalone with the MLP at 64 labels), and that bound is the maximum over many sets, so it is optimistic.
4. **The discarded information is not specific to the anchor's learned first layer.** In almost every cell, anchor + an untrained encoder's last tap (a random nonlinear featurisation of the same raw columns) gains as much as anchor + raw or anchor + the anchor's own first layer. So what is missing is raw-input information that any encoding carries, not something the anchor learned early and then threw away.
5. **The only sizeable remaining headroom is at 16 labels on regression tables** (california-housing +5 to +7 over the best anchor, diamonds +5 to +6). There the 95 % intervals over 3 seeds are wide (often ±5 to ±15), and the random-encoder set is usually the best one.

**Implication for HNC.** A function-preserving walk from the wide VIME anchor has nothing in its inputs left to recover on these tables. From a weaker anchor (VICReg, small), the recoverable information is the same information that concatenating raw columns or random features of them restores for free, or that choosing the better anchor gives directly. We do not see a setting on real tables where label-free HNC steering could beat those free baselines by more than about 1 to 2 points. We recommend **not** running further label-free walks on these tables. If HNC work continues, it needs a setting where the anchor is known to discard information that is *not* linearly or randomly recoverable from its inputs (for example K2-style worlds with nonlinear interactions such as s2·s3, or anchors trained with a task that is the cause of the discard), and it should be judged against anchor + raw and anchor + random-encoder baselines from the start.

## Setup

Driver: `hnc_repr/experiments/anchor_discards.py` (`features`, `probe`, `analyze`); tests in `tests/test_anchor_discards.py`. Generated tables: [`tables.md`](tables.md); per-seed differences: `summary.json`; raw scores per resplit: `raw/`.

**Anchors** (rebuilt per table and seed, since weights are not in git; pretraining is seeded):

| anchor | recipe | final representation | "first layer" |
|---|---|---|---|
| `vime_wide` | K3 stage 2 VIME anchor: 4 residual blocks of width 256, lr 3e-4, up to 10k steps with SSL-validation early stopping (as in R4 nonlinear probes) | tap 4 (256) | tap 1 (stem + first residual block) |
| `vicreg` | K3 VICReg anchor: same backbone, 32-d projector, lr 1e-3 (as in R4 label-free real-table check) | tap 4 (256) | tap 1 |
| `small` | round 1–2 encoder (`tabular.pretrain`): 64 wide, 16-d embedding, 300 steps | 16-d embedding | GELU(first linear), 64 |
| `k2_supervised` | K2 world source anchor A (supervised on s1, 3000 steps) | 64-d rep | first hidden layer (256) |
| `k2_vime` | K2 world VIME anchor B | 64-d rep | first hidden layer |

**Data.** synthetic, adult, california-housing, digits, abalone, diamonds (the K3/E3 tables, capped at 6000 rows by the loader), seeds 0–2. Anchors are pretrained on partition 0; probes use the pooled probe partitions 3+4 (up to 1800 rows). K2 world: one generated world per seed, tasks s2, s3, s4 (4-class) and s2·s3, on the first 1800 probe-pool rows.

**Feature sets.** For each anchor A: `A`, `A+raw`, `A+first`, `A+rand`, plus `raw`, `rand`, `A:first` and `A:all` (all taps) alone. `rand` is the last tap of an untrained encoder of the wide architecture on the same inputs: it carries the raw information through a random nonlinear map, and controls for "more features" and for "any encoding of the inputs".

**Probes** (all hyperparameters by nested CV on the labelled rows only):

- `linear`: protocol v2 tuned logistic / clipped tuned ridge for one block. For `A+X`, the K5 weighted readout: anchor weight 1, extra-block weight tuned over {0, 0.25, 0.5, 1, 2, 4} jointly with the penalty (0 falls back to the anchor alone).
- `kernel`: RBF kernel ridge for one block. For `A+X`, the anchor-centred additive kernel `(K_A + w K_X)/(1 + w)` with `w` tuned over the same grid.
- `mlp`: one hidden layer of 64 ReLU units on the concatenation, penalty and epochs by inner CV (no all-taps sets, to save time).

**Budgets**: 16 and 64 labels (class-covering, nested) and full (half the probe pool), on 10 paired 50/50 resplits (5 for the MLP). Differences are paired within a seed (mean over resplits), then reported as mean ± 95 % t half-width over 3 seeds. Points are accuracy or R² × 100.

**Cost**: anchors about 25 minutes for 21 units on 4 cores (most 10k-step runs stop early); probes about 6.5 hours on 4 cores (MLP 2 h, anchor-centred kernel 3 h, linear 1.5 h).

## Headroom over the best anchor

For each table, probe and budget: the best of the three anchors alone, and how much the best set that adds inputs (`A+raw`, `A+first`, `A+rand` for any anchor, or `raw`) gains over it. The maximum over 9 to 10 sets is biased upwards.

| table | probe | 16 labels | 64 labels | full |
|---|---|---|---|---|
| synthetic | linear | 59.1 `small`; +0.4 `small+first` | 69.1 `vime_wide`; +0.2 `vime_wide+first` | 82.8 `vime_wide`; +1.3 `vime_wide+rand` |
| synthetic | kernel | 60.3 `vicreg`; +0.4 `vicreg+raw` | 71.7 `vicreg`; +0.4 `vicreg+raw` | 85.7 `vime_wide`; +0.3 `vicreg+raw` |
| synthetic | mlp | 64.7 `vime_wide`; +0.9 `vime_wide+first` | 72.7 `vicreg`; +0.6 `vicreg+first` | 88.3 `vime_wide`; +0.9 `vime_wide+first` |
| adult | linear | 77.1 `small`; -0.3 `small+raw` | 80.5 `small`; +0.0 `small+raw` | 83.8 `vime_wide`; +0.6 `small+rand` |
| adult | kernel | 75.2 `vicreg`; +0.3 `vicreg+first` | 79.8 `small`; +0.1 `small+raw` | 83.9 `vime_wide`; +0.5 `vime_wide+rand` |
| adult | mlp | 74.8 `small`; +1.1 `small+first` | 78.2 `vicreg`; +1.7 `small+first` | 83.7 `vime_wide`; +0.6 `vime_wide+rand` |
| california-housing | linear | 36.8 `vime_wide`; +5.6 `vime_wide+rand` | 63.1 `vime_wide`; +2.1 `vime_wide+first` | 77.2 `vime_wide`; +0.5 `vime_wide+first` |
| california-housing | kernel | 31.1 `vime_wide`; +7.3 `vime_wide+rand` | 63.4 `vime_wide`; +1.7 `vime_wide+first` | 78.8 `vime_wide`; +0.1 `vime_wide+first` |
| california-housing | mlp | 33.8 `vime_wide`; +4.5 `vime_wide+rand` | 62.9 `vime_wide`; +0.9 `vime_wide+first` | 78.2 `vime_wide`; +0.4 `vime_wide+first` |
| digits | linear | 79.7 `vicreg`; +0.0 `vicreg+raw` | 92.3 `vicreg`; +0.2 `vicreg+first` | 96.8 `vicreg`; +0.4 `vicreg+rand` |
| digits | kernel | 76.7 `vicreg`; +0.6 `vicreg+raw` | 92.5 `vicreg`; +0.0 `vicreg+raw` | 96.9 `vicreg`; +0.2 `vicreg+first` |
| digits | mlp | 81.6 `vicreg`; +0.3 `vicreg+first` | 92.7 `vicreg`; +0.4 `vicreg+first` | 96.6 `vime_wide`; +0.6 `vicreg+first` |
| abalone | linear | 29.1 `vime_wide`; -4.6 `raw` | 48.7 `vime_wide`; -0.7 `vime_wide+raw` | 57.1 `vime_wide`; +0.4 `vime_wide+first` |
| abalone | kernel | 24.5 `vime_wide`; -2.4 `vime_wide+first` | 47.8 `vime_wide`; +0.6 `vime_wide+first` | 57.1 `vime_wide`; +0.3 `vime_wide+first` |
| abalone | mlp | 28.1 `vime_wide`; +1.7 `vime_wide+first` | 38.5 `vime_wide`; +3.3 `small+first` | 57.2 `vime_wide`; +0.6 `vime_wide+first` |
| diamonds | linear | 84.6 `small`; +5.1 `vicreg+first` | 95.5 `vime_wide`; +0.8 `vime_wide+raw` | 98.2 `vicreg`; +0.3 `vicreg+raw` |
| diamonds | kernel | 85.3 `vime_wide`; +5.8 `vime_wide+rand` | 95.7 `vime_wide`; +0.7 `vicreg+first` | 98.2 `vicreg`; +0.4 `vicreg+first` |
| diamonds | mlp | 82.9 `small`; +1.7 `small+first` | 95.7 `vime_wide`; +0.2 `vime_wide+raw` | 98.0 `vicreg`; +0.4 `vicreg+raw` |

## Per-anchor differences

Each cell is `A+raw − A / A+first − A / A+rand − A` in points (mean over 3 seeds; 95 % intervals are in `tables.md`).

**linear**, points; columns are A+raw / A+first / A+rand minus A

| table | anchor | 16 labels | 64 labels | full |
|---|---|---|---|---|
| synthetic | vime_wide | +0.2 / +0.4 / +0.3 | -0.0 / +0.2 / +0.1 | +0.2 / +0.8 / +1.3 |
| synthetic | vicreg | +0.3 / +0.3 / +0.5 | +0.4 / +0.5 / +0.4 | +0.1 / +0.4 / +3.9 |
| synthetic | small | -0.1 / +0.4 / -0.1 | +1.0 / +1.6 / +1.0 | +6.3 / +7.6 / +10.7 |
| adult | vime_wide | +1.2 / +0.8 / +0.1 | +0.7 / +1.3 / +1.2 | -0.1 / +0.5 / +0.5 |
| adult | vicreg | +0.3 / +0.1 / +0.0 | +0.7 / +0.6 / +0.9 | +0.1 / +0.2 / +0.9 |
| adult | small | -0.3 / -0.3 / -0.4 | +0.0 / -0.0 / -0.1 | +0.5 / +0.5 / +0.7 |
| california-housing | vime_wide | +1.4 / +3.6 / +5.6 | +1.0 / +2.1 / +0.9 | +0.1 / +0.5 / +0.3 |
| california-housing | vicreg | +10.2 / +0.4 / +16.4 | +5.2 / +3.1 / +7.3 | +0.7 / +0.8 / +1.4 |
| california-housing | small | +2.7 / +2.2 / +5.1 | +1.7 / +1.0 / +5.2 | +5.4 / +8.1 / +11.0 |
| digits | vime_wide | +0.0 / +0.0 / +0.0 | +0.0 / -0.1 / +0.0 | +0.1 / +0.1 / -0.1 |
| digits | vicreg | +0.0 / +0.0 / +0.0 | +0.1 / +0.2 / +0.1 | +0.1 / +0.2 / +0.4 |
| digits | small | +0.0 / +0.0 / +0.0 | +2.9 / +2.5 / +2.9 | +4.8 / +4.1 / +4.4 |
| abalone | vime_wide | -4.8 / -5.7 / -5.5 | -0.7 / -1.3 / -2.2 | -0.0 / +0.4 / -0.1 |
| abalone | vicreg | +11.6 / +17.6 / +22.6 | +6.7 / +1.8 / +5.5 | +0.7 / +0.9 / +1.7 |
| abalone | small | -10.5 / -0.5 / +3.4 | +6.7 / +2.9 / +5.1 | +4.2 / +3.8 / +5.6 |
| diamonds | vime_wide | +3.3 / +4.4 / +6.2 | +0.8 / +0.3 / +0.3 | +0.4 / +0.0 / +0.0 |
| diamonds | vicreg | +13.8 / +22.1 / +19.9 | +1.7 / +1.6 / +0.9 | +0.3 / -0.4 / -0.0 |
| diamonds | small | +1.4 / +1.0 / +3.2 | +6.7 / +3.0 / +5.8 | +5.5 / +5.0 / +5.1 |

**kernel**, points; columns are A+raw / A+first / A+rand minus A

| table | anchor | 16 labels | 64 labels | full |
|---|---|---|---|---|
| synthetic | vime_wide | +0.6 / +0.6 / +0.1 | +0.3 / +1.0 / -0.0 | +0.1 / +0.3 / -0.3 |
| synthetic | vicreg | +0.4 / +0.3 / +0.3 | +0.4 / +0.3 / +0.1 | +0.8 / +0.4 / +0.5 |
| synthetic | small | -0.0 / +0.3 / -0.2 | +1.1 / +0.4 / +0.8 | +6.9 / +4.0 / +6.4 |
| adult | vime_wide | +0.4 / +0.9 / -0.0 | +0.5 / +0.8 / +0.8 | +0.0 / +0.3 / +0.5 |
| adult | vicreg | +0.1 / +0.3 / -0.4 | +0.3 / +0.5 / +0.2 | +0.0 / +0.2 / +1.0 |
| adult | small | +0.2 / -0.1 / -0.1 | +0.1 / +0.1 / +0.1 | +0.4 / +0.4 / +0.6 |
| california-housing | vime_wide | +4.8 / +7.0 / +7.3 | -0.7 / +1.7 / +1.0 | -0.0 / +0.1 / -0.0 |
| california-housing | vicreg | +16.4 / +6.1 / +19.4 | +7.4 / +1.7 / +9.0 | +0.5 / +0.8 / +1.0 |
| california-housing | small | +6.8 / +4.7 / +6.2 | +1.2 / +0.8 / +4.2 | +2.9 / +3.2 / +4.6 |
| digits | vime_wide | +0.1 / -0.7 / -0.4 | +0.0 / +0.0 / +0.0 | +0.0 / +0.0 / +0.0 |
| digits | vicreg | +0.6 / +0.5 / -0.6 | +0.0 / +0.0 / +0.0 | +0.1 / +0.2 / +0.1 |
| digits | small | +0.8 / +0.9 / +0.5 | +2.5 / +1.7 / +2.4 | +3.3 / +2.4 / +3.3 |
| abalone | vime_wide | -4.3 / -2.4 / -2.5 | -0.2 / +0.6 / +0.2 | +0.3 / +0.3 / -0.0 |
| abalone | vicreg | +10.7 / +6.9 / +16.8 | +5.9 / +3.4 / +9.2 | +1.3 / +1.1 / +1.6 |
| abalone | small | +4.4 / +3.7 / -2.4 | +10.2 / +10.1 / +12.8 | +3.1 / +3.2 / +3.8 |
| diamonds | vime_wide | +1.9 / +4.0 / +5.8 | +0.1 / +0.5 / +0.2 | +0.1 / +0.1 / +0.1 |
| diamonds | vicreg | +15.8 / +26.1 / +23.7 | +1.2 / +1.6 / +0.6 | +0.3 / +0.4 / +0.1 |
| diamonds | small | +3.6 / -0.8 / +5.8 | +5.6 / +3.4 / +5.2 | +3.6 / +3.7 / +3.7 |

**mlp**, points; columns are A+raw / A+first / A+rand minus A

| table | anchor | 16 labels | 64 labels | full |
|---|---|---|---|---|
| synthetic | vime_wide | -0.1 / +0.9 / +0.2 | +0.4 / +1.4 / +1.1 | -0.0 / +0.9 / +0.9 |
| synthetic | vicreg | +0.3 / +1.1 / +1.1 | +0.2 / +0.6 / -0.2 | +1.0 / +0.9 / +1.8 |
| synthetic | small | +1.6 / +2.7 / +2.4 | +0.9 / +1.3 / +2.6 | +10.1 / +5.1 / +10.5 |
| adult | vime_wide | +0.7 / +1.7 / +1.6 | +0.2 / +0.5 / +0.8 | +0.2 / +0.2 / +0.6 |
| adult | vicreg | +1.1 / +1.0 / +1.6 | +0.4 / +0.5 / +0.8 | +0.4 / +0.2 / +1.1 |
| adult | small | +1.0 / +1.1 / +1.0 | +1.4 / +1.8 / +1.1 | +0.3 / +0.5 / +0.6 |
| california-housing | vime_wide | -0.5 / +3.7 / +4.5 | -0.6 / +0.9 / +0.5 | +0.1 / +0.4 / -0.2 |
| california-housing | vicreg | -0.1 / +5.7 / +16.3 | +3.2 / +3.8 / +9.5 | +0.3 / +1.0 / +1.2 |
| california-housing | small | +7.8 / +8.7 / +17.0 | -1.7 / -2.6 / +2.2 | +5.0 / +6.2 / +7.5 |
| digits | vime_wide | -1.1 / -2.4 / -5.3 | -0.5 / -0.4 / -1.0 | -0.5 / -0.3 / -0.5 |
| digits | vicreg | +0.1 / +0.3 / -4.1 | +0.3 / +0.4 / -0.7 | +0.2 / +0.6 / +0.2 |
| digits | small | +1.0 / +0.9 / -4.3 | +6.2 / +5.0 / +3.8 | +3.4 / +2.6 / +3.1 |
| abalone | vime_wide | -3.5 / +1.7 / -3.0 | -0.4 / +1.2 / +2.2 | -0.3 / +0.6 / +0.4 |
| abalone | vicreg | +7.1 / +16.2 / +30.7 | +3.0 / +5.3 / +13.3 | +0.3 / +2.2 / +3.3 |
| abalone | small | +22.6 / +40.3 / +41.3 | +4.7 / +10.5 / +6.9 | +4.8 / +5.6 / +7.3 |
| diamonds | vime_wide | +3.0 / +8.2 / +11.4 | +0.2 / +0.2 / -0.4 | -0.1 / -0.3 / +0.0 |
| diamonds | vicreg | +3.3 / +18.7 / +16.6 | +2.0 / +3.2 / +2.5 | +0.4 / +0.0 / -0.0 |
| diamonds | small | -1.8 / +1.7 / -0.8 | +5.9 / +4.7 / +6.2 | +6.1 / +5.4 / +6.0 |

**K2 world** (positive control), linear probe

| task | anchor | 16 labels | 64 labels | full |
|---|---|---|---|---|
| s2 | k2_supervised | +84.5 / +81.1 / +68.4 | +88.5 / +87.0 / +82.5 | +50.5 / +51.2 / +50.4 |
| s2 | k2_vime | +2.4 / +2.5 / -0.9 | +0.1 / +1.3 / -0.3 | +0.4 / +1.3 / +0.7 |
| s3 | k2_supervised | +104.1 / +98.4 / +94.3 | +85.7 / +84.3 / +81.7 | +43.4 / +44.2 / +43.1 |
| s3 | k2_vime | +0.3 / +1.8 / -0.8 | -1.0 / +0.7 / +0.3 | +0.4 / +1.1 / +0.4 |
| s4 | k2_supervised | +41.1 / +40.1 / +35.4 | +68.9 / +67.9 / +63.0 | +15.5 / +15.4 / +14.6 |
| s4 | k2_vime | +0.0 / -0.4 / -1.5 | -0.2 / -0.3 / -0.0 | +0.1 / +0.1 / +0.0 |
| s2s3 | k2_supervised | -8.0 / -4.6 / +0.2 | -0.7 / +24.9 / +17.1 | +8.3 / +63.6 / +58.9 |
| s2s3 | k2_vime | -8.9 / -0.9 / -1.8 | -3.8 / +21.6 / +5.3 | -0.3 / +9.3 / +5.7 |

## Observations

- **Wide VIME anchor.** Across six tables and three probe families, `A+raw − A` and `A+first − A` stay within about ±1 point at 64 and full labels, except california-housing at 64 labels (+1 to +2 with the first layer) and diamonds at 16 labels (+2 to +6 for every extra set, the random encoder included). Its last tap already keeps what the inputs offer these probes.
- **VICReg anchor.** It is the best anchor on digits, but on the regression tables it is poor at low labels (abalone R² −10 at 16 labels against +29 for VIME; diamonds 67 against 83). Adding anything (raw, first layer, random features) repairs this, by up to +26 points. At full labels the gaps shrink to about +1.
- **Small anchor.** Its 16-dimensional embedding discards information on synthetic (+4 to +11 at full labels), digits (+2.5 to +5 at full labels), abalone, california-housing and diamonds (+3 to +11), while adult shows nothing. This is the narrow-output regime where round 1–2 HNC gains appeared, and those gains were matched by a wider anchor; this test shows the same: the information is in the inputs and a random encoder recovers it.
- **Random encoder versus learned first layer.** Pooled over tables, anchors, probes and budgets, `A+rand` is within the seed noise of `A+raw` and `A+first`, and often larger (for VICReg at 16 labels on california-housing and abalone it is the largest). The trained first layer is never systematically better than random features of the same inputs.
- **K2 world.** For the supervised anchor every extra set recovers the discarded factors, and here too the random encoder is nearly as good as raw or the first layer. Only on s2·s3 (a product of factors) at 64 labels does the first layer beat raw and random features under the linear probe (+25 versus −1 and +17), the one case of useful nonlinear features specific to the trained network. The VIME anchor in the same world keeps s2, s3 and s4 (gains ≤ 1.3 points at 64 and full labels) and loses part of s2·s3 at 64 labels (+5 to +22 from its first layer).
- **16 labels.** Many 16-label differences on regression tables are large but have intervals wider than the effect (R² at 16 labels swings by tens of points between seeds). We read only the 64-label and full-label cells as evidence.

## Limitations

- Three seeds per cell; 16-label regression cells are too noisy to rank sets.
- Feature sets are compared under readouts that can down-weight the extra block (linear, kernel) but not under the MLP, which takes the plain concatenation; MLP differences are therefore a slightly conservative estimate of what the extra block offers.
- The "first layer" of the SSL encoders is tap 1, which already includes one residual block; the stem alone is affine in the raw columns and adds nothing beyond `raw` for linear probes.
- `rand` is a random function of the raw columns, so `A+rand` is a control for featurisation, not a no-information control. A no-information control (for example row-permuted features) was not run; the tuned readouts can set the extra weight to 0, which bounds the harm from pure noise for the linear and kernel probes.
- The tables are small (at most 6000 rows, 900 labelled at full budget). An anchor could discard information that only matters with many more labels.

## Reproduce

```bash
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.anchor_discards features --workers 4   # ~25 min
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.anchor_discards probe --workers 4      # ~6.5 h
python -m hnc_repr.experiments.anchor_discards analyze
```

Set `OMP_NUM_THREADS=1` in the shell before launching (setting it inside the driver is too late for BLAS).
