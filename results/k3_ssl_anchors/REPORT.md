# K3: wide multilayer encoders and alternative SSL anchors

Round 3b, brief K3 (`plans/round3b-briefs.md`). Branch `claude/project-thread-8ob921`.

## Question

Does a wide residual encoder whose preserved function is a narrow SSL output (VICReg, SCARF, Barlow Twins, or a VIME decoder) give HNC representation-observable freedom that the round 1 and 2 anchors (16-dimensional embedding, full-rank heads) did not, and do members of such an anchor carry information, at any layer, that the anchor's own layers do not?

## Short answer

STAGE2_SHORT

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

STAGE2_BODY

## Verdict

VERDICT

## Caveats

- 3 seeds (scouting) and 5 tables in stage 1, 3 tables in stage 2; per-table intervals over 3 seeds are wide.
- Recipe grids are small (two learning rates per objective, fixed corruption rates and loss weights from the papers); a larger, label-free search could move the joint-embedding anchors.
- VICReg uses a 32-dimensional projector as the brief specified; the original method uses a wide expander, which may matter for how much information the backbone keeps.
- The regression probe (`tuned_ridge`) uses block scaling, not total-variance scaling, so raw + anchor concatenations weight blocks differently from the classification probe (as noted in G4).

## Notes for the README

NOTES
