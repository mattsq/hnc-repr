# K3: wide multilayer encoders and alternative SSL anchors

Round 3b, brief K3 (`plans/round3b-briefs.md`). Branch `claude/project-thread-8ob921`.

## Question

Does a wide residual encoder whose preserved function is a narrow SSL output (VICReg, SCARF, Barlow Twins, or a VIME decoder) give HNC representation-observable freedom that the round 1 and 2 anchors (16-dimensional embedding, full-rank heads) did not, and do members of such an anchor carry information, at any layer, that the anchor's own layers do not?

## Short answer

**No.** With a wide residual backbone and a narrow preserved output, HNC walks do move the anchor's deeper layers much further than in rounds 1 and 2 (last-tap affine R² against the anchor falls to 0.64 to 0.90, against 0.95 to 0.98 for the round 2 anchor), but the movement does not turn into probe gains. Across 3 tables, 2 anchors (VICReg and VIME) and 3 seeds, **no steered bank beats an independent ensemble of the same size, or a random-direction walk of similar drift, at any tap**. Pooled over the six (table, anchor) groups at the last tap, residual banks of 4 are −0.9 ± 1.0 points against the independent ensemble and −0.9 ± 0.8 against the random walk at full labels, and −2.2 ± 2.3 and −2.0 ± 1.7 at 64 labels; no group has an interval above zero against either control. The steered walks put their movement where the steering objective rewards it (the last tap), and that movement is worse for probes than the random walk's. The only sizeable bank-over-anchor gains (synthetic VICReg, +2.7 to +4.3 points) come with an anchor that lost information in pretraining (below the untrained floor in stage 1), and are matched by independent and random-walk banks. HNC members cost 0.4 to 2.7 times an independent pretraining run of the same anchor.

- **Stage 1 (anchor quality, 5 tables, 3 seeds).** Widening and deepening the encoder fixes the round 2 anchor problem. The wide VIME anchor beats the raw linear probe at full labels on 5 of 5 tables (every interval above zero), where F3's anchor beat raw on 2 of 10. But an **untrained** encoder of the same architecture is a strong floor: it also beats raw on 4 of 5 tables, by +8.4 R² points on california-housing. Against that floor, wide VIME wins on 4 to 5 of 5 tables (by +2 to +3 points where the interval excludes zero: california-housing, digits, abalone), while VICReg, Barlow Twins and SCARF beat it on only 1 to 3 (clearly only on digits, where VICReg is the best anchor: all taps +8.6 ± 1.8 points over the floor at 64 labels). At 64 labels the joint-embedding anchors lose to raw on california-housing and abalone. **The best anchor for later work is wide VIME** (VICReg on image-like tables such as digits).

## Setup

### Encoder (`hnc_repr/ssl_anchors.py`)

- Backbone: `Linear(columns, 256)`, then 4 pre-norm residual blocks `h ← h + W2 GELU(W1 LayerNorm(h))` of width 256, then a final LayerNorm and the objective's head. About 0.6 M parameters (F3's anchor: about 0.1 M).
- Taps: the residual stream after each block (`tap1` to `tap4`, 256 columns each). `forward(x)` returns `(preserved output, all taps concatenated)`, so `tabular.functional_model` and `core.continuation_step` work unchanged and any member's taps come from the same call (tested).
- Objectives, each with an MLP head `256 → 256 → out`:
  - **VIME**: out = reconstruction and mask logits (2 × columns), on a VIME-corrupted input (p = 0.3).
  - **VICReg**: out = a 32-dimensional projector; two views with cells replaced by draws from the empirical marginal (p = 0.3); weights 25 / 25 / 1.
  - **Barlow Twins**: the same projector and views; off-diagonal weight 1/32.
  - **SCARF**: the same projector, L2-normalised; InfoNCE between a clean row and a corrupted view (p = 0.6), temperature 1.
  - **random**: the same architecture (VIME head), left at its seeded initialisation.
- Training follows `pretrain_strong`: AdamW, warm-up then cosine decay, batch 128, at most 10,000 steps, early stopping on an SSL validation split of the pretraining partition, best state restored.
- Recipe selection (label-free, as in F3): per objective, learning rate 1e-3 or 3e-4 by mean rank of SSL validation loss within (table, seed). Chosen: VIME 3e-4, VICReg 1e-3, Barlow 1e-3, SCARF 1e-3.

### Probes

Protocol v2 via `strong_anchor.Prober`: the probe-train and probe-test partitions pooled and split 50/50 ten times (stratified for classification); "full" trains on the whole train half, "l64" on 64 class-covering rows of it. Classification: `evaluation.tuned_probe` (total-variance scaling, nested C). Regression: `strong_anchor.tuned_ridge(..., clip=True)`. Each tap, all four taps concatenated ("all"), raw, raw + tap4 and raw + all are probed on the same splits. Differences are paired by seed; intervals are 95 % t-intervals over 3 seeds (scouting, as the brief allows for stages 1 and 2). Probe pools: synthetic 1,200 rows, adult 1,800 (the manifest's 6,000-row subsample), california-housing 6,000, digits 540, abalone 1,254.

### Code added

- `hnc_repr/ssl_anchors.py` (new): encoder, losses, `pretrain_ssl`, `preserved_rows`, and walk diagnostics (`effective_rank`, `decoder_jacobian_rank`, `affine_r2`).
- `hnc_repr/experiments/ssl_anchors.py` (new): `stage1`, `select`, `analyze1`, `stage2`, `analyze2`.
- `hnc_repr/pretraining.py`: G3's backward-compatible `ENCODER_SIZES` and `PretrainConfig.max_seconds`, cherry-picked from `claude/project-thread-hpowmq` and now tested (defaults unchanged, so F3 reproduces). Not used by K3's runs.
- `hnc_repr/anchor_recipes.py`: G4's partial module, cherry-picked from `claude/project-thread-9x5llw` as the brief asked. K3 does not import it: `ssl_anchors.py` reimplements SCARF on the residual backbone. It is untested and could be dropped at integration.
- `tests/test_ssl_anchors.py`: 19 tests (shapes, taps, functional-model compatibility, losses, deterministic pretraining, continuation preserving each objective's output, diagnostics, the G3 additions).

## Stage 1 results

Full tables: `stage1/tables.md`; per-unit data: `stage1/raw/`; summary: `stage1/summary.json`.

### Tables where the anchor beats raw or the untrained encoder (of 5; mean over 3 seeds)

| labels | objective | best tap > raw | last tap > raw | all taps > raw | best tap > random | last tap > random | all taps > random | best tap > raw, interval above 0 | all > raw, interval above 0 |
|---|---|---|---|---|---|---|---|---|---|
| full | VIME | 5 | 5 | 5 | 4 | 4 | 5 | 5 | 5 |
| full | VICReg | 5 | 4 | 5 | 3 | 1 | 2 | 3 | 3 |
| full | Barlow | 5 | 4 | 5 | 3 | 1 | 2 | 2 | 2 |
| full | SCARF | 5 | 5 | 5 | 3 | 3 | 3 | 3 | 2 |
| 64 | VIME | 5 | 4 | 4 | 5 | 4 | 4 | 1 | 3 |
| 64 | VICReg | 2 | 2 | 2 | 2 | 1 | 2 | 1 | 1 |
| 64 | Barlow | 2 | 2 | 2 | 1 | 1 | 1 | 1 | 1 |
| 64 | SCARF | 3 | 2 | 3 | 3 | 1 | 3 | 1 | 1 |

"Best tap" is chosen per table after the fact, so its counts are optimistic; "last tap" and "all taps" are fixed in advance.

### All taps concatenated, full labels: points over raw and over the untrained encoder's taps

| table | raw | VIME − raw | VIME − random | VICReg − raw | VICReg − random | Barlow − random | SCARF − random | random − raw |
|---|---|---|---|---|---|---|---|---|
| synthetic (acc.) | 0.767 | +7.3 ± 0.5 | +0.9 ± 4.0 | +3.0 ± 4.2 | −3.4 ± 3.0 | −3.7 ± 1.9 | +0.4 ± 5.6 | +6.4 ± 3.9 |
| adult (acc.) | 0.834 | +0.9 ± 0.3 | +0.0 ± 0.5 | +0.3 ± 0.7 | −0.6 ± 1.4 | −0.7 ± 0.8 | −0.7 ± 1.7 | +0.9 ± 0.8 |
| california-housing (R²) | 0.669 | +11.1 ± 2.7 | +2.7 ± 1.1 | +8.8 ± 3.0 | +0.3 ± 1.3 | +0.7 ± 1.3 | +0.6 ± 0.5 | +8.4 ± 1.7 |
| digits (acc.) | 0.941 | +2.1 ± 1.0 | +2.0 ± 1.5 | +3.1 ± 1.2 | +3.0 ± 1.1 | +2.7 ± 0.3 | +1.6 ± 0.5 | +0.0 ± 1.4 |
| abalone (R²) | 0.537 | +3.9 ± 2.4 | +1.5 ± 0.9 | +1.7 ± 0.8 | −0.7 ± 1.2 | −0.3 ± 1.2 | −1.0 ± 0.9 | +2.4 ± 1.8 |

At 64 labels (all taps): VIME − raw is +1.5 (synthetic), −0.3 (adult), +4.5 (california), +5.4 (digits), +3.7 ± 13 (abalone); VICReg − raw is −2.8 (california), +8.5 (digits), −5.1 (abalone). Full per-tap numbers are in `stage1/tables.md`.

### Observations

- **Depth and width, not the objective, did most of the work.** The untrained residual encoder alone gains +6.4 (synthetic), +8.4 (california) and +2.4 (abalone) points over raw at full labels: a wide random nonlinear feature map is a real baseline here, as G4's one-seed scout suggested. Any claim that an anchor (or a bank built from it) "learns" something must be made against this floor.
- **VIME learns more than the floor; the joint-embedding objectives mostly do not**, except on digits, where every trained objective beats the floor (VICReg by +3.0 full, +8.6 at 64 labels) and the floor is no better than raw. Digits is the most image-like table, where invariance to cell corruption is a sensible prior.
- **Joint-embedding anchors hurt at 64 labels on regression tables** (california, abalone), and their deeper taps are worse than early taps there (for example abalone VICReg at 64 labels: tap1 0.413, tap4 0.357). Their tap spectra are much lower-rank than VIME's (effective rank of tap4: abalone 23 against 76, california 59 against 103), consistent with invariance training discarding information that the regression targets need.
- **Intermediate taps matter.** The best single tap is often not the last (VICReg and Barlow: tap1 to tap3 on 4 of 5 tables), and the concatenation of all taps is usually at least as good as the best tap. Stage 2 therefore compares banks with the anchor's own concatenated taps.
- **Pretraining cost** (selected recipes, one thread): VIME 38 to 110 s, joint-embedding objectives 80 to 180 s per anchor; early stopping between 2,400 and 9,900 steps.

## Stage 2 results

Setup. Tables synthetic, adult and california-housing; seeds 0 to 2 (scouting); anchors are the selected VICReg and VIME stage 1 models. Per (table, seed, anchor): steering rows = the first 512 rows of the steer partition; preserved output = the head's output on those rows and a frozen corrupted copy (1,024 rows); steering objective on the last tap (residual novelty or logdet against all previous members); 20 steps of size 0.2 per member, `accept='drift'`, damping 1e-2, CG 30, drift tolerance 2 % of the held-out output variance (2e-2 × mean output variance, on the steering rows, as mean squared drift / 2); every member starts from the anchor, 4 members per bank. Random-walk control: the same walk with a random direction (`objective=None`) every step, started at step size 10 and cut back by the same drift tolerance (at step 0.2 a random 600k-parameter direction moved neither outputs nor taps: drift 0, affine R² 1.000, so the control was not drift-matched; the larger start brings its held-out drift to 0.053 to 0.074 of the output variance, against 0.043 to 0.109 for the steered walks). Other controls: the anchor, raw, raw + anchor (last tap), the anchor's 4 taps concatenated, duplicated anchor, an independent ensemble (anchor + m anchors pretrained from seeds 100+), a single wider anchor (width 512, last tap, 512 columns), and the untrained encoder of the same architecture. Each bank is probed per tap: tap k of the bank is the concatenation of tap k of the anchor and its members. Banks of 2 and all tap-4-only controls are probed at the last tap only (to keep the stage near budget).

Full tables: `stage2/tables.md`; summary with every interval: `stage2/summary.json`; raw: `stage2/raw/`.

### Pooled over the six (table, anchor) groups, banks of 4: points, mean of group means ± 95 % interval across groups (groups with interval above / below zero)

| labels | tap | bank | − anchor | − independent | − random walk | − untrained encoder | − anchor all taps |
|---|---|---|---|---|---|---|---|
| full | tap1 | residual | +1.0 ± 1.1 (0↑ 0↓) | −0.5 ± 0.7 (0↑ 4↓) | −0.4 ± 0.6 (1↑ 2↓) | +1.7 ± 2.4 (0↑ 0↓) | — |
| full | tap1 | random walk | +1.4 ± 1.5 (3↑ 0↓) | −0.0 ± 0.8 (0↑ 1↓) | — | +2.1 ± 2.2 (0↑ 0↓) | — |
| full | tap4 | residual | +0.6 ± 1.1 (2↑ 0↓) | −0.9 ± 1.0 (0↑ 4↓) | −0.9 ± 0.8 (0↑ 1↓) | +0.5 ± 1.1 (1↑ 0↓) | −0.0 ± 1.3 (1↑ 1↓) |
| full | tap4 | logdet | +0.8 ± 1.9 (1↑ 1↓) | −0.8 ± 1.6 (0↑ 2↓) | −0.8 ± 1.2 (0↑ 2↓) | +0.6 ± 1.1 (1↑ 2↓) | +0.1 ± 2.1 (1↑ 2↓) |
| full | tap4 | random walk | +1.5 ± 1.4 (2↑ 0↓) | −0.0 ± 0.6 (0↑ 0↓) | — | +1.4 ± 1.8 (1↑ 1↓) | +0.8 ± 1.4 (1↑ 1↓) |
| 64 | tap1 | residual | +0.9 ± 1.7 (0↑ 0↓) | −0.0 ± 0.6 (0↑ 0↓) | −0.2 ± 0.6 (0↑ 1↓) | +0.5 ± 1.0 (1↑ 0↓) | — |
| 64 | tap4 | residual | −0.8 ± 0.8 (0↑ 1↓) | −2.2 ± 2.3 (0↑ 2↓) | −2.0 ± 1.7 (0↑ 1↓) | −1.8 ± 3.2 (0↑ 2↓) | −1.9 ± 1.8 (0↑ 1↓) |
| 64 | tap4 | logdet | −0.2 ± 1.8 (0↑ 1↓) | −1.6 ± 2.6 (0↑ 2↓) | −1.4 ± 2.1 (0↑ 2↓) | −1.2 ± 2.1 (1↑ 2↓) | −1.3 ± 2.0 (1↑ 1↓) |
| 64 | tap4 | random walk | +1.2 ± 1.1 (2↑ 0↓) | −0.2 ± 0.6 (1↑ 0↓) | — | +0.2 ± 2.9 (2↑ 1↓) | +0.1 ± 0.6 (0↑ 0↓) |

Taps 2 and 3 sit between taps 1 and 4 (`stage2/tables.md`).

### Last tap, banks of 4, full labels, per group (points, ± 95 % interval over 3 seeds)

| table | anchor | bank | score | − anchor | − independent | − random walk | − untrained encoder | − wider anchor | − anchor all taps |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | VICReg | residual | 0.820 | +2.7 ± 1.5 | −0.0 ± 2.5 | −0.9 ± 4.6 | +0.2 ± 1.6 | +0.7 ± 3.1 | +2.4 ± 1.5 |
| synthetic | VICReg | logdet | 0.836 | +4.3 ± 0.9 | +1.6 ± 3.1 | +0.6 ± 2.8 | +1.8 ± 4.0 | +2.3 ± 2.3 | +4.0 ± 0.9 |
| synthetic | VIME | residual | 0.833 | +0.4 ± 1.6 | −2.4 ± 1.4 | −2.1 ± 2.1 | +1.4 ± 4.6 | −0.7 ± 2.1 | −0.8 ± 1.0 |
| synthetic | VIME | logdet | 0.835 | +0.6 ± 1.5 | −2.1 ± 1.5 | −1.8 ± 2.3 | +1.6 ± 4.4 | −0.5 ± 1.8 | −0.5 ± 1.2 |
| adult | VICReg | residual | 0.834 | −0.0 ± 1.9 | −0.1 ± 1.2 | −0.5 ± 1.2 | −0.7 ± 0.9 | −0.1 ± 1.6 | −0.3 ± 1.6 |
| adult | VIME | residual | 0.838 | +0.1 ± 0.7 | −0.4 ± 0.3 | −0.0 ± 0.9 | −0.3 ± 0.7 | +0.1 ± 0.8 | −0.5 ± 0.6 |
| california-housing | VICReg | residual | 0.755 | +0.7 ± 0.2 | −0.8 ± 0.6 | −0.4 ± 1.1 | +0.3 ± 1.1 | +0.8 ± 1.1 | −0.2 ± 0.6 |
| california-housing | VIME | residual | 0.773 | +0.1 ± 0.9 | −1.7 ± 0.5 | −1.4 ± 1.5 | +2.1 ± 1.4 | −1.1 ± 1.2 | −0.8 ± 0.8 |
| california-housing | VIME | logdet | 0.764 | −0.9 ± 0.8 | −2.6 ± 1.7 | −2.3 ± 1.6 | +1.2 ± 1.2 | −2.0 ± 2.7 | −1.7 ± 0.9 |

The california-housing rows above (and in the pooled table) use walks whose CG did not fully converge; the damping 0.1 re-run below, with converged walks, gives the same conclusions.

### Walk diagnostics (mean over seeds and the 4 members)

| table | anchor | walk | held-out drift / output var. | CG rel. residual, mean (max) | novelty vs anchor, tap4 | affine R² tap1 | tap2 | tap3 | tap4 | Jacobian rank, anchor → member | member s | independent s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | VICReg | residual | 0.063 | 0.29 (0.62) | 0.036 | 0.926 | 0.903 | 0.896 | 0.892 | 32 → 32 | 76 | 56 |
| synthetic | VICReg | random | 0.062 | 0.05 (0.12) | 0.019 | 0.960 | 0.944 | 0.939 | 0.937 | 32 → 32 | 75 | 56 |
| synthetic | VIME | residual | 0.048 | 0.03 (0.08) | 0.095 | 0.995 | 0.979 | 0.919 | 0.681 | 40 → 40 | 74 | 34 |
| synthetic | VIME | random | 0.065 | 0.01 (0.03) | 0.020 | 0.989 | 0.968 | 0.948 | 0.932 | 40 → 40 | 84 | 34 |
| adult | VICReg | residual | 0.059 | 0.04 (0.56) | 0.062 | 0.949 | 0.902 | 0.882 | 0.879 | 32 → 32 | 75 | 122 |
| adult | VIME | residual | 0.069 | 0.08 (0.16) | 0.089 | 0.992 | 0.975 | 0.937 | 0.829 | 199 → 199 | 94 | 111 |
| adult | VIME | random | 0.058 | 0.02 (0.03) | 0.008 | 0.995 | 0.989 | 0.984 | 0.979 | 199 → 199 | 112 | 111 |
| california-housing | VICReg | residual | 0.080 | 0.29 (0.72) | 0.189 | 0.986 | 0.948 | 0.876 | 0.704 | 32 → 32 | 75 | 152 |
| california-housing | VIME | residual | 0.075 | **0.91 (2.42)** | 0.188 | 0.997 | 0.971 | 0.850 | 0.643 | 28 → 28 | 86 | 103 |
| california-housing | VIME | logdet | 0.089 | **1.18 (2.13)** | 0.091 | 0.995 | 0.958 | 0.883 | 0.799 | 28 → 28 | 92 | 103 |
| california-housing | VIME | random | 0.074 | 0.35 (0.70) | 0.014 | 0.998 | 0.987 | 0.974 | 0.962 | 28 → 28 | 94 | 103 |

All rows (including logdet and the other random walks) are in `stage2/tables.md`. Every step was accepted in every walk (20 of 20); with `accept='drift'` the objective fell on 0 to 0.4 steps per walk. The head Jacobian keeps full rank (the preserved output's dimension, 28 to 199) in every member: there is no head-rank collapse here, unlike the round 2 linear-head anchor.

### California-housing re-run with a converged projection (damping 0.1)

Same settings, damping 0.1 instead of 1e-2 (`results/k3_ssl_anchors_d0.1/`, run with `stage2 --tables california-housing --damping 0.1 --out results/k3_ssl_anchors_d0.1`). Mean CG relative residual is now 0.003 to 0.09 (maxima 0.26), within the shared rule. The conclusions do not change: the converged walks give the same pattern as the unconverged ones.

| anchor | bank (last tap, 4 members) | score | − anchor | − independent | − random walk | − untrained encoder | − anchor all taps | CG residual, mean (max) | affine R² tap4 |
|---|---|---|---|---|---|---|---|---|---|
| VICReg | residual | 0.757 | +0.9 ± 1.0 | −0.5 ± 1.4 | −0.0 ± 2.3 | +0.6 ± 0.8 | +0.1 ± 1.4 | 0.003 (0.017) | 0.763 |
| VICReg | logdet | 0.754 | +0.6 ± 1.1 | −0.9 ± 1.5 | −0.4 ± 2.4 | +0.2 ± 0.9 | −0.3 ± 1.5 | 0.004 (0.019) | 0.879 |
| VICReg | random walk | 0.758 | +1.0 ± 1.5 | −0.5 ± 1.5 | — | +0.6 ± 2.7 | +0.1 ± 1.3 | 0.000 | 0.986 |
| VIME | residual | 0.777 | +0.4 ± 0.6 | −1.3 ± 0.5 | −1.0 ± 1.1 | +2.5 ± 0.9 | −0.4 ± 0.6 | 0.072 (0.209) | 0.719 |
| VIME | logdet | 0.764 | −0.8 ± 1.2 | −2.5 ± 0.9 | −2.3 ± 0.4 | +1.3 ± 0.3 | −1.6 ± 1.2 | 0.089 (0.262) | 0.859 |
| VIME | random walk | 0.787 | +1.4 ± 1.5 | −0.3 ± 1.2 | — | +3.5 ± 0.4 | +0.6 ± 1.6 | 0.007 (0.018) | 0.972 |

At 64 labels the last-tap residual banks are −4.3 ± 5.4 (VICReg) and −4.5 ± 4.5 (VIME) against the independent ensemble. Converged VIME members are 1.0 times an independent run in cost (138 s each); VICReg members 0.4 times.

### Observations

- **The freedom is real and sits in the last block.** With 256-wide taps and a 32- to 199-dimensional preserved output, residual steering moves the last tap to affine R² 0.64 to 0.89 against the anchor while keeping held-out output drift at 5 to 8 % of the output variance; the first tap stays at 0.93 to 1.00. This is much more representational change than the round 2 default regime (0.95 to 0.98 at the only probed layer), achieved without collapsing the head.
- **The moved directions are not useful to a linear probe.** Steered last-tap banks are consistently worse than random-walk banks of similar drift, and worse at 64 labels than the anchor itself (pooled −0.8 ± 0.8). Out-of-sample novelty of residual members against the anchor (0.04 to 0.19) is 2 to 13 times that of random-walk members, and buys nothing: novelty is not information about the targets.
- **The random walk is the strongest HNC-style bank**, and it ties the independent ensemble (pooled −0.0 ± 0.6 at the last tap, full labels). An independent ensemble is the cheaper way to get the same thing on these tables: members cost 0.4 to 2.7 times an independent pretraining run (cheapest for VICReg on california, dearest for VIME on synthetic, whose anchors stop early).
- **Banks do not beat the anchor's own concatenated taps** (pooled −0.0 ± 1.3 for residual at the last tap): the information a bank adds is largely what earlier layers of the anchor already hold.
- **Synthetic VICReg is the only group with clear bank-over-anchor gains** (+2.7 to +4.3, logdet also +4.0 ± 0.9 over the anchor's concatenated taps), but every bank type (independent, random walk, steered) gains about as much there, and this anchor is the one stage 1 found below the untrained floor; banks recover what its pretraining discarded rather than revealing HNC-specific structure.

## Verdict

- **Hypothesis 1 (wide residual SSL anchors give HNC more representation-observable freedom): supported.** Members move the last tap far more than in rounds 1 and 2 (affine R² down to 0.64 to 0.90), with drift held to a few percent of the output variance and no head-rank collapse.
- **Hypothesis 2 (intermediate-layer members carry information the anchor's own layers do not, on more tables than F3 found): not supported.** No tap of any steered bank beats the independent ensemble or the drift-matched random walk with an interval above zero in any group; at 64 labels steered last-tap banks lose to the anchor. Pooled over groups, the anchor's own concatenated taps match the banks.
- **Best anchor for later work: wide VIME** (beats raw on 5 of 5 tables and the untrained floor on 4 to 5 in stage 1). VICReg only on image-like tables (digits).
- **Stage 3 (10 tables, 5 seeds) is not justified by these results** on its own: the brief makes it conditional on K1 and K2 showing usable freedom, and stage 2 found freedom that is not usable for probes. If K1 or K2 find a steering signal that targets useful directions, the stage 3 driver is ready (`stage2 --tables ... --seeds 0 1 2 3 4`).

## Caveats

- 3 seeds (scouting) and 5 tables in stage 1, 3 tables in stage 2; per-table intervals over 3 seeds are wide, and the pooled intervals are across only 6 groups.
- CG convergence: the shared rule asks for a mean relative residual under 0.3 per member. At damping 1e-2 and CG 30 this held on adult and synthetic VIME, was borderline for VICReg on synthetic and california (0.29 to 0.33 mean, maxima 0.6 to 0.75), and failed for VIME on california (0.9 to 1.2). California was re-run at damping 0.1 with converged CG (residual 0.003 to 0.09); results agree with the unconverged run, so the pooled table keeps the damping 1e-2 runs for uniform settings.
- Walks are short (20 steps) and tolerance-limited; K4 studies long walks. The steering objective reads only the last tap.
- The wider-anchor control is a single width-512 anchor for both bank sizes (512 columns at the last tap against 768 or 1,280 for banks of 2 and 4), to save pretraining time.
- Stage 2 took about 3.5 hours on 4 cores (over the 3-hour guide), plus the california re-run; the container restarted once, and the last units resumed from cached walks (deterministic).
- Recipe grids are small (two learning rates per objective, fixed corruption rates and loss weights from the papers); a larger, label-free search could move the joint-embedding anchors.
- VICReg uses a 32-dimensional projector as the brief specified; the original method uses a wide expander, which may matter for how much information the backbone keeps.
- The regression probe (`tuned_ridge`) uses block scaling, not total-variance scaling, so raw + anchor concatenations weight blocks differently from the classification probe (as noted in G4).

## Notes for the README

- K3 adds `hnc_repr/ssl_anchors.py`: a wide residual MLP (4 pre-norm blocks of width 256, about 0.6 M parameters) with taps after every block and VIME, VICReg, Barlow Twins, SCARF or untrained heads; `forward` returns `(preserved output, all taps)` so HNC runs on it unchanged. Driver `python -m hnc_repr.experiments.ssl_anchors stage1|select|analyze1|stage2|analyze2`.
- Wide residual anchors fix the round 2 anchor-quality problem: wide VIME beats a raw linear probe on 5 of 5 tables at full labels (F3's anchor: 2 of 10). But an untrained encoder of the same architecture already beats raw on 4 of 5; report any anchor or bank against this floor.
- Wide VIME beats the untrained floor on 4 to 5 of 5 tables; VICReg, Barlow Twins and SCARF only on 1 to 3 (they are best on digits and hurt regression tables at 64 labels). Use wide VIME as the default anchor.
- On these anchors HNC moves the last layer a lot (affine R² against the anchor 0.64 to 0.90) without head-rank collapse, but steered banks never beat an independent ensemble or a random-direction walk of similar drift, at any layer; at 64 labels they lose to the anchor. Members cost 0.4 to 2.7 times an independent pretraining run.
- A random parameter direction of the steered walks' step size barely moves a 0.6 M-parameter network (drift 0); random-walk controls need a larger step (here 10, cut back by the drift tolerance) to be drift-matched.
- VIME on california-housing needs damping 0.1 for CG 30 to converge (residual about 0.9 at 1e-2); with it, conclusions are unchanged.
