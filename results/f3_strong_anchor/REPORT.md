# F3: Stronger anchor pretraining, then a fair HNC retest

Round 2 brief F3 (`plans/followup-briefs.md`). Driver: `hnc_repr/experiments/strong_anchor.py`. New pretraining module: `hnc_repr/pretraining.py`. Tests: `tests/test_pretraining.py`.

## Question

1. Can longer, validated SSL pretraining give an anchor worth expanding: one that beats a raw linear probe on most tables and has an informative mask head?
2. On that anchor, do HNC banks (residual and logdet steering) beat the duplicated anchor, an independent ensemble and a single wider anchor, and is an HNC member cheap enough relative to an independent pretraining run that HNC wins on cost where it only ties on accuracy?

## Short answer

- **The stronger anchor is better than the round 1 anchor, but it does not beat raw linear on most tables.** Its interval is above raw on 2 of 10 tables (abalone, california-housing), and clearly below raw on synthetic and diamonds. It beats the round 1 anchor with an interval above zero on 4 of 10 (digits +4.2, abalone +4.4, california-housing +4.0, breast-cancer +0.9 points).
- **The mask head becomes informative where the task allows it.** Held-out mask AUROC rises on all 10 tables (from 0.50–0.58 to 0.55–0.86), and mask accuracy is above the majority rate on 8 of 10. On synthetic and digits the head stays at the majority rate. On synthetic this is partly a property of the task: 4 of the 20 columns are independent noise, so a marginal redraw in them cannot be detected.
- **H1 (low-label gain) does not revive.** At 64 labels, HNC minus anchor pools to about 0 (+0.0 to +0.3 points), and HNC trails the independent ensemble of the same size (pooled −0.5 to −1.0 points; interval below zero on up to 3 tables, above zero on none).
- **H2 revives only partly.** At full labels, HNC banks beat the anchor and the duplicated anchor on several tables (logdet: 6 of 10 tables for 4 members, both comparisons). With the tuned probe, the duplicated anchor gains nothing, so these gains are not the round 1 duplication artefact. But HNC never beats the single wider anchor (0 of 10 tables, pooled −0.8 points), and it trails the independent ensemble of the same size (pooled −0.4 to −0.8 points). Synthetic is the only table where HNC beats the independent ensemble with an interval above zero.
- **Cost:** with the stronger anchor, one HNC member takes 0.4–0.6 of an independent pretraining run on the large tables (they pretrain for about 4,700–9,000 steps), but 0.85–1.1 on the small tables (early stopping ends pretraining at about 1,200–2,200 steps). At roughly matched cost (4 HNC members against 2 independent members), HNC ties the independent ensemble at full labels (pooled −0.1 ± 1.2 points) and trails it at 64 labels (−0.8 ± 1.7). A single wider anchor costs about 1.2 pretraining runs and is still the strongest control.

## Setup

### Pretraining (`hnc_repr/pretraining.py`)

`pretrain_strong(pool, PretrainConfig(...))` trains a `tabular.TabularEncoder` (or a subclass with a deeper backbone or MLP heads, same `forward` contract, so `functional_model` and `continuation_step` work unchanged) with:

- AdamW (lr 1e-3, weight decay 1e-2), batch 128, 5% linear warm-up, then cosine decay to 1e-5 over the step budget;
- early stopping on an **SSL validation split carved from the pretraining partition only** (15%, at least 8 rows), with frozen validation corruption (2 draws per row), evaluated every `max(25, steps/60)` steps, patience 10 evaluations; the best validation state is restored;
- optional class-balanced mask loss (`pos_weight = (1 − p)/p`);
- width and depth options, and `heads='mlp'` (one hidden GELU layer of `width` units in each head). The probed embedding stays 16-dimensional in every recipe.

### Stage 1: anchor quality

- Tables: `synthetic`, `breast-cancer` and the 8 E3 manifest tables (loaded with `datasets.load_table`, `get_splits` and `encode`, as in `run_benchmark.py`). Seeds 0 to 4.
- Grid (24 recipes): steps {300, 3,000, 10,000} (maximum; early stopping can end sooner) × width {64, 256} × mask loss {unweighted, balanced} × heads {linear, MLP}. The round 1 anchor (`tabular.pretrain`, 300 steps, width 64, constant lr, no validation) and the raw encoded columns are scored alongside.
- SSL metrics are measured on the **source hold-out partition** (disjoint from the pretraining rows for every anchor, the old one included): reconstruction MSE, unweighted mask BCE, mask accuracy against the majority rate, mask balanced accuracy and mask AUROC.
- Probes follow E2's pool design: probe-train and probe-test are pooled and split 50/50 ten times (stratified for classification); "full" trains on the whole train half and "l64" on a 64-row subset. Classification uses `evaluation.tuned_probe` (nested C). Regression uses `tuned_ridge` (the same block scaling, alpha by efficient leave-one-out on the labelled rows), with test features clipped to the labelled rows' range (see Caveats).
- **Selection without labels:** for each (table, seed), recipes are ranked by SSL validation reconstruction MSE (identical in meaning across mask weightings). The recipe with the lowest mean rank in each size class wins. Classes: small (< 1,000 rows: breast-cancer, diabetes, penguins, wine) and large (the other 6). Chosen recipes (`stage1/selection.json`):
  - large: `s10000_w256_unw_mlp` (up to 10,000 steps, width 256, unweighted mask loss, MLP heads);
  - small: `s3000_w256_unw_mlp` (up to 3,000 steps, otherwise the same).

### Stage 2: fair retest

- With the chosen recipe, on all 10 tables, seeds 0 to 4: an HNC chain of 4 members per objective (residual, logdet). Banks of 2 and 4 are prefixes, and each member is steered against the anchor and all earlier members. Settings: 20 continuation steps, step size 0.1, tolerance 1e-3, `cg_steps=50`, damping 1e-3, 256 steering rows with frozen corruption, `diagnostics=True`. F1 had not reported when this run started, so these are the brief's defaults. F1 (PR #9) has since recommended `cg_steps=50`, which matches.
- Controls on the same probe splits: anchor; raw; raw + anchor; duplicated anchor (m + 1 copies); independent ensemble (anchor + m anchors pretrained with the same recipe and seeds `seed + 100 + i`); and a single wider anchor (same recipe, embedding 16(m + 1)).
- Per member, the run logs held-out teacher MSE, steering drift, in-sample and out-of-sample residual novelty (out-of-sample on clean pretraining plus hold-out rows, disjoint from steering rows), accepted steps, mean CG relative residual and projected cosine. Wall time is logged for the anchor, each HNC member and each independent member.
- Differences are paired across seeds, with 95% t-intervals over 5 seeds. "Pooled" is the mean of the 10 per-table mean differences, with a t-interval across tables, plus counts of tables whose interval lies entirely above (↑) or below (↓) zero.

## Results

### Anchor quality (stage 1, chosen recipe; points are accuracy or R² × 100)

| table | metric | raw | old anchor | new anchor | new − raw | new − old | new − raw (64 labels) | mask AUROC old → new | mask acc. new (majority) | best step |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | acc | 0.769 | 0.724 | 0.720 | −4.8 ± 1.0 | −0.4 ± 0.6 | −1.8 ± 2.0 | 0.503 → 0.549 | 0.701 (0.701) | 1,826 |
| breast-cancer | acc | 0.954 | 0.949 | 0.958 | +0.3 ± 0.5 | +0.9 ± 0.8 | +0.1 ± 1.0 | 0.521 → 0.632 | 0.720 (0.704) | 2,200 |
| abalone | R² | 0.533 | 0.502 | 0.546 | +1.3 ± 1.0 | +4.4 ± 1.7 | +0.8 ± 4.2 | 0.577 → 0.855 | 0.838 (0.704) | 7,578 |
| adult | acc | 0.838 | 0.838 | 0.831 | −0.7 ± 1.0 | −0.6 ± 0.5 | +0.4 ± 2.0 | 0.500 → 0.545 | 0.704 (0.700) | 8,632 |
| california-housing | R² | 0.663 | 0.641 | 0.681 | +1.8 ± 0.4 | +4.0 ± 1.8 | −1.7 ± 3.4 | 0.521 → 0.743 | 0.761 (0.701) | 9,005 |
| diabetes | R² | 0.320 | 0.336 | 0.294 | −2.6 ± 4.8 | −4.2 ± 9.5 | −5.9 ± 6.0 | 0.543 → 0.707 | 0.730 (0.698) | 1,520 |
| diamonds | R² | 0.961 | 0.916 | 0.868 | −9.2 ± 8.2 | −4.7 ± 9.5 | −7.0 ± 3.6 | 0.510 → 0.680 | 0.736 (0.701) | 8,898 |
| digits | acc | 0.938 | 0.897 | 0.939 | +0.1 ± 0.8 | +4.2 ± 2.2 | +3.8 ± 0.6 | 0.506 → 0.561 | 0.701 (0.701) | 4,681 |
| penguins | acc | 0.985 | 0.986 | 0.980 | −0.5 ± 1.1 | −0.5 ± 1.3 | −0.4 ± 1.1 | 0.540 → 0.667 | 0.730 (0.693) | 1,680 |
| wine | acc | 0.949 | 0.943 | 0.965 | +1.6 ± 3.4 | +2.2 ± 2.6 | +1.9 ± 3.0 | 0.554 → 0.648 | 0.718 (0.699) | 1,240 |

Held-out reconstruction MSE falls on every table (for example digits 0.488 → 0.304, abalone 0.170 → 0.095). The full per-recipe factor table is in `stage1/tables.md`. No recipe beats raw on more than 5 of 10 tables, and the median over tables of (recipe − raw) is negative for every recipe (−0.2 to −2.0 points). Better SSL validation loss does not translate into better probes. For example, on adult the probe falls slightly as reconstruction improves. The recipe that would have been best in hindsight by full-label probe differs on almost every table (`stage1/summary.json`, `oracle_recipe`), so no single recipe chosen without labels can do much better.

### Fair retest (stage 2): pooled over the 10 tables (points)

| m | objective | labels | HNC − anchor | HNC − duplicated | HNC − independent | HNC − wider |
|---|---|---|---|---|---|---|
| 2 | residual | full | +1.3 ± 1.2 (3↑ 0↓) | +1.3 ± 1.4 (2↑ 0↓) | −0.4 ± 1.2 (1↑ 2↓) | −0.8 ± 1.4 (0↑ 1↓) |
| 2 | logdet | full | +1.2 ± 1.2 (6↑ 0↓) | +1.3 ± 1.2 (4↑ 0↓) | −0.5 ± 1.3 (1↑ 3↓) | −0.8 ± 1.5 (0↑ 3↓) |
| 4 | residual | full | +1.6 ± 1.4 (5↑ 1↓) | +1.6 ± 1.5 (3↑ 0↓) | −0.8 ± 0.9 (1↑ 2↓) | −0.8 ± 0.6 (0↑ 2↓) |
| 4 | logdet | full | +1.6 ± 1.4 (6↑ 0↓) | +1.6 ± 1.5 (6↑ 0↓) | −0.8 ± 0.9 (0↑ 2↓) | −0.8 ± 0.5 (0↑ 1↓) |
| 2 | residual | 64 | +0.1 ± 1.0 (2↑ 0↓) | +0.0 ± 0.9 (2↑ 0↓) | −0.7 ± 1.1 (0↑ 3↓) | −0.9 ± 1.2 (0↑ 2↓) |
| 2 | logdet | 64 | +0.3 ± 0.8 (1↑ 0↓) | +0.3 ± 0.7 (1↑ 0↓) | −0.5 ± 0.6 (0↑ 3↓) | −0.6 ± 1.0 (0↑ 2↓) |
| 4 | residual | 64 | +0.0 ± 1.7 (1↑ 0↓) | −0.0 ± 1.4 (2↑ 0↓) | −1.0 ± 1.3 (0↑ 0↓) | −1.6 ± 1.4 (0↑ 2↓) |
| 4 | logdet | 64 | +0.1 ± 1.6 (1↑ 0↓) | +0.0 ± 1.3 (1↑ 1↓) | −1.0 ± 1.2 (0↑ 3↓) | −1.5 ± 1.1 (0↑ 2↓) |

Selected per-table rows (full labels, 4 members, logdet; the complete tables, both objectives, both bank sizes and both budgets, are in `stage2/tables.md`):

| table | HNC − anchor | HNC − duplicated | HNC − independent | HNC − wider | independent − anchor |
|---|---|---|---|---|---|
| synthetic | +5.5 ± 1.8 | +5.4 ± 1.8 | +1.1 ± 1.4 | −2.3 ± 2.8 | +4.4 ± 2.0 |
| breast-cancer | −0.3 ± 0.4 | −0.1 ± 0.5 | −0.4 ± 0.8 | −0.1 ± 0.5 | +0.1 ± 0.9 |
| abalone | +0.6 ± 0.5 | +0.6 ± 0.4 | −1.5 ± 0.7 | −0.5 ± 1.5 | +2.1 ± 0.8 |
| adult | +1.1 ± 0.9 | +1.0 ± 1.0 | +0.3 ± 0.5 | −0.0 ± 0.3 | +0.8 ± 0.5 |
| california-housing | +3.6 ± 2.1 | +3.6 ± 2.1 | −1.2 ± 1.6 | −1.2 ± 2.9 | +4.8 ± 2.1 |
| diabetes | +2.4 ± 4.4 | +1.3 ± 4.3 | −0.9 ± 2.7 | −1.3 ± 5.7 | +3.3 ± 4.3 |
| diamonds | +3.0 ± 1.2 | +4.5 ± 3.0 | −3.7 ± 7.5 | −1.1 ± 8.5 | +6.6 ± 6.9 |
| digits | +0.5 ± 0.3 | +0.3 ± 0.1 | −0.7 ± 0.5 | −1.1 ± 0.9 | +1.2 ± 0.8 |
| penguins | +0.1 ± 0.4 | +0.1 ± 0.6 | −0.4 ± 0.7 | −0.2 ± 0.9 | +0.5 ± 0.8 |
| wine | −0.4 ± 1.5 | −0.3 ± 1.0 | −0.6 ± 1.3 | +0.1 ± 1.8 | +0.1 ± 0.9 |

The duplicated anchor matches the anchor within about 0.1 to 0.2 points on most tables under the tuned probe, as F2 also found. Where "HNC − anchor" and "HNC − duplicated" agree, the HNC gain is not the round 1 block-scaling artefact. On synthetic, adult and digits, raw + anchor is at least as good as any bank (`summary.json`, `raw_anchor`): for example synthetic raw + anchor 0.777 against HNC 0.776, and digits 0.951 against 0.944.

### Roughly cost-matched (4 HNC members against an independent ensemble of 2; points)

| objective | labels | pooled | tables ↑ / ↓ | notable tables |
|---|---|---|---|---|
| residual | full | −0.1 ± 1.2 | 1 / 1 | synthetic +2.9 ± 1.4; digits −0.8 ± 0.2 |
| logdet | full | −0.1 ± 1.2 | 1 / 1 | synthetic +2.8 ± 2.3; digits −0.6 ± 0.2 |
| residual | 64 | −0.8 ± 1.7 | 1 / 1 | diabetes +3.3 ± 2.0; adult −0.8 ± 0.3 |
| logdet | 64 | −0.7 ± 1.7 | 1 / 1 | diabetes +3.5 ± 3.4 (not significant); adult −1.2 ± 0.3 |

(One row per objective and budget is shown here. The full per-table rows are in `stage2/tables.md`.)

### Cost (mean wall seconds per member)

| table | anchor s (best step) | independent member s | residual member s (ratio) | logdet member s (ratio) |
|---|---|---|---|---|
| synthetic | 32.3 (1,826) | 26.0 | 28.4 (1.09) | 29.5 (1.13) |
| breast-cancer | 13.6 (2,200) | 11.8 | 10.3 (0.87) | 9.9 (0.84) |
| abalone | 70.8 (7,578) | 76.0 | 46.9 (0.62) | 43.3 (0.57) |
| adult | 60.0 (8,632) | 43.0 | 16.8 (0.39) | 17.4 (0.40) |
| california-housing | 66.9 (9,005) | 59.0 | 29.6 (0.50) | 29.6 (0.50) |
| diabetes | 10.1 (1,520) | 7.9 | 8.6 (1.09) | 8.5 (1.07) |
| diamonds | 36.3 (8,898) | 37.1 | 22.3 (0.60) | 22.7 (0.61) |
| digits | 58.4 (4,681) | 48.1 | 29.1 (0.61) | 22.9 (0.48) |
| penguins | 10.0 (1,680) | 9.1 | 8.2 (0.90) | 7.8 (0.86) |
| wine | 6.6 (1,240) | 5.2 | 5.5 (1.06) | 5.6 (1.07) |

For comparison, round 1 found an HNC member cost 1x to 2.9x a 300-step independent member (E1). The ratio falls because the anchor now pretrains 5x to 30x longer, while a 20-step continuation with 50 CG steps costs about the same. A wider anchor costs about 1.2 independent runs (0.75 to 1.5; `times.wide` in the raw JSON) and matches or beats the HNC bank of 4 on every table (pooled +0.8 points over it). On cost and accuracy together it is therefore the strongest option tested.

### Solver diagnostics

- Steps were accepted almost everywhere (100% except diamonds 94–99% and abalone 99%). Held-out teacher MSE stayed at 2e-3 to 6e-2. It is highest on the small tables (wine 3.5e-2 to 6.2e-2), where the steering partition has only 35 to 114 rows and the null space fitted on them generalises worst.
- Mean CG relative residual after 50 steps is below 0.2 on synthetic, adult and digits. It is about 0.8 to 1.2 on breast-cancer, wine, diabetes and penguins, and 2.4 to 3.4 on abalone, california-housing and diamonds. On those tables the projection is effectively unsolved: a relative residual above 1 means CG has not reduced the residual at all. A wider MLP-headed anchor seems to make the damped Gauss–Newton system much worse conditioned there. This should be checked before trusting any steering result on those tables.
- In-sample novelty overstates out-of-sample novelty by about 1.0x to 2.6x (largest on wine and digits). Logdet steering produces about 2.5x to 5.5x less residual novelty than residual steering but the same probe gains, as F1 found for CG settings: probe gain does not follow residual novelty.

## Verdict

- **Anchor quality: partly supported.** About 30x longer pretraining with a schedule, early stopping and MLP heads gives a clearly better SSL model (lower held-out reconstruction error on every table, an informative mask head on 8 of 10). It gives a better probe than the round 1 anchor on 4 of 10 tables. It does **not** beat a raw linear probe on most tables (2 of 10 with an interval above zero, 5 of 10 by point estimate). Balanced mask loss only moves the decision threshold (AUROC unchanged) and was never selected.
- **H1 (low-label gain): not supported, unchanged from round 1.** At 64 labels no bank reliably beats the anchor, and HNC trails the independent ensemble.
- **H2 (full-label gain from null-space steering): weakly supported against the anchor, not supported against fair controls.** HNC banks beat the anchor and the duplicated anchor on up to 6 of 10 tables, so with a strong anchor and a tuned probe the gain is real and not a duplication artefact. HNC loses to a single wider anchor on every table by point estimate or within its interval, and trails an independent ensemble of the same size. At roughly matched cost it ties the independent ensemble at full labels and trails it at 64 labels.
- **Cost claim: supported only on the large tables.** An HNC member costs 0.4–0.6 of an independent run there, but that does not turn ties into wins, because a wider anchor is cheaper still and better.

## Caveats

- **Clipped ridge probe for regression.** On diamonds, a few test rows far outside the labelled rows' range produced linear extrapolations of R² −1 to −9 on some resplits (stage 1, seeds 0 and 3), dominating the means. All stage 2 regression scores and the stage 1 anchor-quality table use `tuned_ridge(clip=True)`, which clips each test feature to the range it takes on the labelled rows (label-free, train-only). Stage 1 stored unclipped scores for all 24 recipes. `stage1/reprobe/` re-scores raw, the old anchor and the chosen anchor with both versions; its unclipped scores reproduce stage 1 exactly (`matches_stage1` is true for all 20 units). The per-recipe factor table in `stage1/tables.md`, and the "oracle" recipe for the regression tables, still use unclipped scores (summarised by medians to limit the damage). Classification is unaffected.
- **Wall times are noisy.** After a session restart, two copies of the stage 2 driver ran at once for about 50 minutes (8 processes on 4 cores; each wrote identical files, as runs are deterministic). That affected the abalone units and the first units of the next tables. Ratios are computed within each unit, where all timings share the same load, but absolute seconds are not comparable across tables.
- **Selection rule.** Recipes were chosen by SSL validation reconstruction MSE only, as the brief requires. Using total SSL loss would have penalised the balanced mask loss by construction. A different label-free rule (for example mask AUROC) would pick different recipes. Stage 1 shows that no label-free rule tested here predicts probe quality well.
- **No random-direction bank.** F2 (PR #8) found that random-direction endpoints gain +4.0 points on synthetic under a tuned probe and recommends adding a random bank to the control set. This run does not include one, so part of the HNC − anchor gain may come from moving at all rather than from the steering objective.
- **Probe scaling.** Stage 2 uses `evaluation.tuned_probe` with round 1 block scaling and nested C, as the shared rules required while F2 was open. F2 makes total-variance scaling the new default. With tuned C, the duplicated-anchor gain here is already near zero, so the conclusions should not change, but the numbers are not under F2's default.
- **Small tables.** Wine (178 rows), penguins (344), diabetes (442) and breast-cancer (569) have probe pools of 54 to 171 rows and steering partitions of 35 to 114 rows, so their intervals are wide and their drift is high.
- **Unsolved CG on three regression tables.** See solver diagnostics. HNC results on abalone, california-housing and diamonds come from essentially unprojected directions.
- Continuation used 20 steps of size 0.1. E2 found that longer chains move endpoints further, and that may change the gains (F1 shows probe gain tracks how far the embedding moves).

## Notes for the README

- `hnc_repr/pretraining.py`: `pretrain_strong(pool, PretrainConfig(steps=..., width=..., heads='mlp', balanced_mask=...))` returns `(model, log)`. The model is a `TabularEncoder`, so `functional_model` works unchanged. The SSL validation split comes from the pretraining partition only, and the log records the best step, validation history and wall time. Recommended label-free recipe: up to 10,000 steps (large tables) or 3,000 (small), width 256, unweighted mask loss, MLP heads.
- The 300-step anchor's mask head is uninformative partly because the 16-dimensional embedding feeds linear heads; MLP heads or a larger embedding fix that. On synthetic, mask accuracy at the majority rate is close to the Bayes limit for the 4 independent noise columns.
- For regression probes, clip test features to the labelled rows' range (`strong_anchor.tuned_ridge(clip=True)`). Unclipped ridge probes can produce very negative R² on diamonds.
- Commands:
  - `python -m hnc_repr.experiments.strong_anchor stage1 --workers 4` (about 2 hours on 4 cores)
  - `python -m hnc_repr.experiments.strong_anchor select`
  - `python -m hnc_repr.experiments.strong_anchor reprobe --workers 4`
  - `python -m hnc_repr.experiments.strong_anchor stage2 --workers 4` (about 2.5 hours)
  - `python -m hnc_repr.experiments.strong_anchor analyze`
- Include a single wider anchor in every HNC comparison. In this run it is the control HNC never beats.

## Files

- `hnc_repr/pretraining.py`, `hnc_repr/experiments/strong_anchor.py`, `tests/test_pretraining.py` (17 tests).
- `results/f3_strong_anchor/stage1/`: `raw/` (50 units, all 24 recipes), `reprobe/` (clipped regression re-probe), `selection.json`, `summary.json`, `tables.md`.
- `results/f3_strong_anchor/stage2/`: `raw/` (50 units), `summary.json`, `tables.md`.

Environment: Python 3.13, torch 2.15.0 (CPU, one thread per process, 4 processes), scikit-learn 1.10.0.
