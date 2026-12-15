# F2: Evaluation protocol v2 (probe default, standard controls, disjoint novelty)

## Question

Round 1's default probe (`probes.probe`: each block standardised and scaled by 1/sqrt(width), fixed C = 1) gave a 4x duplicated anchor +1.4 to +1.7 points on breast-cancer, as much as every HNC method (E2, E5). Which probe makes the duplicated-anchor gain vanish while keeping real gains, and which round 1 conclusions change under it? The brief's hypothesis: with nested-tuned C (and, separately, with whole-representation standardisation) the duplicated-anchor gain falls to zero within its interval on breast-cancer and synthetic, while the full-label synthetic gain of residual and logdet banks survives.

## Short answer

- **New default: total-variance scaling with nested-tuned C (variant f).** Each feature is standardised on the training rows, then the whole representation is divided by sqrt(total width), and C is chosen by 5-fold log loss on the labelled rows over 1e-2 to 1e5. `probes.probe(...)` and `evaluation.tuned_probe(...)` now do this by default.
- **Why this one.** Total-variance scaling is exactly invariant to duplicated blocks for any L2-penalised linear probe. With k copies, the penalty-minimising weight split gives the same fit as one copy (variant e shows a duplicated-anchor gain of exactly 0.0 ± 0.0 in every cell). Tuning C then removes the underfitting that a fixed C = 1 causes on synthetic. Variant f's duplicated-anchor gain is within ±0.1 points of zero everywhere on the E2 pool, and it ranks methods like the other tuned variants (Spearman 0.72 to 0.99 against global standardisation with tuned C).
- **The hypothesis holds, with one correction.** Nested-tuned C removes the artefact under either scaling (variants b, d, f: at most ±0.2 points on the E2 pool). Whole-representation standardisation **with C = 1** (variant c) does not fix it: it still shrinks the effective penalty k-fold. It moves the breast-cancer gain from +1.4 to +0.4 points and gives -0.7 to -1.1 points on synthetic at 64 labels. The full-label synthetic gain of residual and logdet banks survives and roughly doubles: +8.0 ± 1.6 and +8.1 ± 1.7 points over the anchor (C = 1: +3.7 ± 1.5 and +4.9 ± 2.0).
- **Breast-cancer: no HNC gain survives.** Under every tuned variant every HNC bank is within ±0.6 points of the anchor and of the duplicated anchor, and slightly below the independent ensemble (-0.3 to -0.7). The round 1 breast-cancer gains were the probe artefact.
- **A new caveat: random endpoints are not equivalent to copies under a tuned probe.** At full labels on synthetic, a random-direction bank (held-out teacher MSE 1.4e-4, out-of-sample novelty about 0) gains +4.0 ± 1.4 points over the anchor under f. Tuned C goes to 1e4 for it (1e2 for residual, 1 to 10 for the anchor), so the probe amplifies the tiny differences between nearly identical blocks. Steering still adds +4.0 ± 1.3 (residual) and +4.1 ± 1.4 (logdet) over random endpoints. A random-direction bank should be part of the control set for any claim that steering helps.

## Setup

- Code:
  - `hnc_repr/probes.py`: `FeatureTransform` with `scaling` in {block, global, total}, `probe(c='tuned' | number, scaling=...)`, and `V2_CS`.
  - `hnc_repr/evaluation.py`: `select_c` and `tuned_probe` take `scaling`. `BlockTransform` keeps the round 1 transform.
  - `hnc_repr/controls.py`: the standard control set (anchor, raw, raw + anchor, duplicated anchor, independent ensemble, wider anchor) and pretraining helpers.
  - `hnc_repr/novelty.py`: in-sample and out-of-sample residual novelty with a disjointness check.
  - `hnc_repr/experiments/protocol_v2.py`: driver and analysis. Tests are in `tests/test_protocol_v2.py`.
- Embeddings: E2's members=4 cells rebuilt with E2's own `Context` (same anchor, splits, corruption draws and teacher). Settings: step 0.2, tolerance 1e-2, 10 continuation steps, 12 CG steps, damping 1e-3. Objectives: residual, logdet, cka and random. Datasets: `synthetic` and `breast-cancer`, seeds 0 to 4. `continuation_step` ran with `diagnostics=True`. Banks of 2 members are the first 2 of the 4.
- Controls per seed: anchor; raw linear (preprocessed columns); raw + anchor; duplicated anchor (m + 1 copies); independent ensemble (seeds seed+100+i, as in E2); single wider anchor (embedding 16(m + 1), hidden width 64·sqrt(m + 1), as in E1), for m = 2 and 4.
- Probe variants:

  | | scaling | C |
  |---|---|---|
  | a | block (1/sqrt(block width)), round 1 `probes.probe` | 1 |
  | b | block, E1 `tuned_probe` | nested-tuned, grid 1e-3 to 1e3 |
  | c | global standardisation | 1 |
  | d | global standardisation | nested-tuned, grid 1e-2 to 1e5 |
  | e | total variance (standardise, then / sqrt(total width)) | 1 |
  | f | total variance | nested-tuned, grid 1e-2 to 1e5 |

- Probe pool: E2's design. Probe-train and probe-test are pooled (1,200 rows for synthetic, 171 for breast-cancer) and resplit 10 times 50/50, stratified. "full" trains on the whole train half and "l64" on a class-covering 64-row subset. Accuracy is averaged over the 10 resplits, and the splits are shared by all representations within a seed.
- E5 protocol check: the anchor and duplicated anchor on the original single probe split (85 or 600 train rows), full labels and 5 draws of 64 labels.
- Statistics: mean over 5 seeds ± 95% t half-width of per-seed paired differences, in accuracy points.
- Reproduction check: variant a reproduces E2's numbers exactly (for example synthetic, members 4, full labels: residual +3.7 ± 1.5 and logdet +4.9 ± 2.0; breast-cancer duplicated anchor +1.4 ± 0.9 full and +1.7 ± 0.9 at 64 labels).

Run it with:

```
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.protocol_v2 run --out results/f2_protocol --workers 4
python -m hnc_repr.experiments.protocol_v2 analyze --out results/f2_protocol
```

Set `OMP_NUM_THREADS=1`: without it, each worker's BLAS threads oversubscribe the cores and the run is several times slower. The run took about 13 minutes on 4 cores (about 2.5 min per breast-cancer seed and 5.3 min per synthetic seed, mostly the tuned probes). Every table is in `tables.md`, aggregates are in `summary.json`, and per-seed results are in `raw/`.

## Results

### Duplicated-anchor gain over the anchor (E2 probe pool)

| dataset | labels | members | a: block, C=1 | b: block, tuned | c: global, C=1 | d: global, tuned | e: total, C=1 | f: total, tuned |
|---|---|---|---|---|---|---|---|---|
| breast-cancer | full | 2 | +1.1 ± 0.7 | +0.1 ± 0.1 | +0.4 ± 0.4 | +0.1 ± 0.2 | +0.0 ± 0.0 | -0.0 ± 0.1 |
| breast-cancer | full | 4 | +1.4 ± 0.9 | +0.1 ± 0.3 | +0.4 ± 0.3 | +0.0 ± 0.2 | +0.0 ± 0.0 | -0.1 ± 0.1 |
| breast-cancer | 64 | 2 | +1.1 ± 0.4 | +0.0 ± 0.3 | -0.1 ± 0.3 | -0.2 ± 0.7 | +0.0 ± 0.0 | -0.0 ± 0.2 |
| breast-cancer | 64 | 4 | +1.7 ± 0.9 | -0.2 ± 0.4 | -0.1 ± 0.5 | -0.1 ± 0.6 | +0.0 ± 0.0 | +0.0 ± 0.2 |
| synthetic | full | 2 | -0.0 ± 0.2 | -0.0 ± 0.2 | +0.1 ± 0.1 | +0.0 ± 0.2 | -0.0 ± 0.0 | -0.0 ± 0.0 |
| synthetic | full | 4 | +0.0 ± 0.3 | +0.1 ± 0.1 | +0.1 ± 0.2 | -0.0 ± 0.1 | -0.0 ± 0.0 | -0.0 ± 0.1 |
| synthetic | 64 | 2 | -0.3 ± 0.2 | -0.5 ± 0.5 | -0.7 ± 0.2 | +0.3 ± 0.7 | -0.0 ± 0.0 | -0.0 ± 0.0 |
| synthetic | 64 | 4 | -0.7 ± 0.4 | -0.0 ± 0.3 | -1.1 ± 0.4 | +0.2 ± 0.4 | +0.0 ± 0.0 | -0.0 ± 0.0 |

The E5 protocol (single original split) gives the same picture. Variant a gives +0.7 to +1.4 points on breast-cancer, variant e gives exactly 0, and variant f stays within ±0.2 points. The tuned global variant d is noisier there (synthetic 64 labels +1.8 ± 2.0 and +2.0 ± 2.4), because fold-level C choices can differ between one copy and k copies. Variant f cannot be affected that way, because its fold losses are the same for one copy and k copies. See `tables.md`.

### HNC gains under the round 1 probe (a) and the new default (f), members = 4

| dataset | labels | bank | a: vs anchor | f: vs anchor | f: vs duplicated anchor | f: vs independent | f: vs wider anchor |
|---|---|---|---|---|---|---|---|
| synthetic | full | residual | +3.7 ± 1.5 | +8.0 ± 1.6 | +8.0 ± 1.7 | +2.6 ± 2.3 | +0.4 ± 1.4 |
| synthetic | full | logdet | +4.9 ± 2.0 | +8.1 ± 1.7 | +8.1 ± 1.7 | +2.6 ± 2.2 | +0.5 ± 2.0 |
| synthetic | full | cka | +0.7 ± 1.0 | +3.9 ± 3.5 | +3.9 ± 3.5 | -1.6 ± 3.6 | -3.7 ± 3.5 |
| synthetic | full | random | -0.0 ± 0.3 | +4.0 ± 1.4 | +4.0 ± 1.4 | -1.5 ± 1.4 | -3.6 ± 0.7 |
| synthetic | full | independent | +3.6 ± 0.7 | +5.5 ± 1.3 | +5.5 ± 1.3 | 0 | -2.2 ± 1.4 |
| synthetic | full | wider anchor | +3.0 ± 1.3 | +7.6 ± 1.5 | +7.7 ± 1.6 | +2.2 ± 1.4 | 0 |
| synthetic | 64 | residual | -0.2 ± 1.0 | -0.0 ± 0.5 | -0.0 ± 0.5 | -0.3 ± 0.6 | +0.0 ± 0.8 |
| synthetic | 64 | logdet | -0.2 ± 0.5 | -0.2 ± 0.3 | -0.2 ± 0.2 | -0.5 ± 0.6 | -0.2 ± 1.0 |
| synthetic | 64 | cka | +0.1 ± 0.4 | +0.6 ± 0.3 | +0.6 ± 0.3 | +0.3 ± 0.6 | +0.6 ± 0.9 |
| synthetic | 64 | random | -0.7 ± 0.4 | -0.0 ± 0.1 | -0.0 ± 0.1 | -0.3 ± 0.6 | +0.0 ± 0.9 |
| breast-cancer | full | residual | +1.4 ± 1.0 | -0.1 ± 0.4 | -0.0 ± 0.3 | -0.4 ± 0.8 | -0.4 ± 1.1 |
| breast-cancer | full | logdet | +1.4 ± 1.0 | -0.2 ± 0.4 | -0.1 ± 0.3 | -0.4 ± 0.8 | -0.5 ± 1.1 |
| breast-cancer | full | cka | +1.4 ± 0.8 | -0.0 ± 0.4 | +0.1 ± 0.5 | -0.3 ± 0.4 | -0.3 ± 1.2 |
| breast-cancer | full | random | +1.4 ± 1.0 | -0.1 ± 0.1 | +0.0 ± 0.1 | -0.4 ± 0.6 | -0.4 ± 0.9 |
| breast-cancer | 64 | residual | +1.5 ± 0.9 | +0.0 ± 0.4 | +0.0 ± 0.5 | -0.3 ± 0.2 | -0.3 ± 0.4 |
| breast-cancer | 64 | logdet | +1.6 ± 0.9 | -0.2 ± 0.7 | -0.2 ± 0.8 | -0.5 ± 0.6 | -0.5 ± 0.6 |
| breast-cancer | 64 | cka | +1.5 ± 0.8 | -0.3 ± 0.4 | -0.3 ± 0.4 | -0.7 ± 0.3 | -0.6 ± 0.6 |
| breast-cancer | 64 | random | +1.7 ± 0.8 | -0.1 ± 0.2 | -0.1 ± 0.2 | -0.5 ± 0.6 | -0.4 ± 0.7 |

Paired comparisons between objectives under f (synthetic, full labels, members 4): residual minus random +4.0 ± 1.3, logdet minus random +4.1 ± 1.4, logdet minus residual +0.1 ± 1.4, residual minus cka +4.1 ± 3.0, cka minus random -0.1 ± 3.0. At 64 labels: cka minus random +0.6 ± 0.2 and residual minus cka -0.6 ± 0.5. Raw linear on synthetic: +4.5 ± 0.9 over the anchor at full labels under f, and +0.5 ± 0.8 on breast-cancer.

### Rank agreement

Spearman correlation of mean gains over the anchor across the 17 non-anchor representations, against variant d:

| dataset | labels | a | b | c | e | f |
|---|---|---|---|---|---|---|
| breast-cancer | full | -0.21 | 0.91 | 0.92 | 0.42 | 0.72 |
| breast-cancer | 64 | -0.43 | 0.75 | 0.74 | 0.21 | 0.85 |
| synthetic | full | 0.71 | 0.99 | 0.94 | 0.71 | 0.99 |
| synthetic | 64 | 0.63 | 0.79 | 0.19 | 0.85 | 0.80 |

On breast-cancer every difference is within noise, so its rank correlations mostly measure noise. The round 1 probe's ranking there is anti-correlated with the tuned ones, because a puts every bank with 3 or 5 blocks above the 1-block representations.

### Members: drift, novelty and CG residual (means over the 4 members and 5 seeds)

| dataset / objective | held-out teacher MSE | novelty in-sample | novelty out-of-sample | in / out | CG relative residual |
|---|---|---|---|---|---|
| breast-cancer / residual | 9.6e-3 | 0.029 ± 0.006 | 0.016 ± 0.003 | 1.79 ± 0.28 | 1.64 |
| breast-cancer / logdet | 8.5e-3 | 0.006 ± 0.001 | 0.005 ± 0.000 | 1.15 ± 0.06 | 1.55 |
| breast-cancer / cka | 2.5e-3 | 0.001 ± 0.000 | 0.002 ± 0.001 | 0.82 ± 0.11 | 2.22 |
| breast-cancer / random | 1.6e-4 | 0.000 | 0.000 | 0.78 ± 0.05 | 2.35 |
| synthetic / residual | 7.1e-3 | 0.056 ± 0.010 | 0.041 ± 0.006 | 1.34 ± 0.07 | 1.41 |
| synthetic / logdet | 8.3e-3 | 0.022 ± 0.001 | 0.018 ± 0.001 | 1.17 ± 0.04 | 1.30 |
| synthetic / cka | 1.2e-3 | 0.003 ± 0.001 | 0.004 ± 0.001 | 0.88 ± 0.02 | 1.82 |
| synthetic / random | 1.4e-4 | 0.000 | 0.000 | 0.84 ± 0.01 | 2.28 |

Out-of-sample novelty uses the pretraining pool plus the source hold-out (2,000 rows for synthetic, 283 for breast-cancer), which are disjoint from the 256 steering rows. These numbers reproduce E2's finding: in-sample novelty overstates out-of-sample novelty by 1.3 to 1.8 times for residual steering and about 1.15 times for logdet, with no overstatement for cka or random. With the default 12 CG steps the CG relative residual stays above 1 (the residual norm is larger than the right-hand side's), which agrees with E4's finding that 12 CG steps leave the projection unsolved.

## Verdict

- **Default:** `probes.probe(train_blocks, test_blocks, y_train, y_test)` is now total-variance scaling with nested-tuned C over `probes.V2_CS` (1e-2 to 1e5). `evaluation.tuned_probe(...)` uses the same scaling and grid by default and also returns AUROC, log loss and the chosen C. Recommended call for new experiments: `tuned_probe(blocks_train, blocks_test, y_train, y_test, seed=seed)` on the E2-style resplit pool. Use `controls.control_set(...)` for the controls and `novelty.novelty_report(...)` for novelty on disjoint rows.
- **Justification:** variant f is the only variant that is invariant to exact duplication by construction and also tunes the penalty. It removes the artefact (all duplicated-anchor gains within ±0.1 points), keeps real gains (the synthetic full-label residual and logdet gains survive and grow), and agrees in ranking with the other tuned probes. Variant e is also exactly invariant, but with C = 1 it underfits even more than a on multi-block banks (synthetic full labels, residual with 4 members: 74.2% under e, 76.0% under a, 80.4% under f), so a fixed C hides the full-label gains.
- **Hypothesis:** supported for nested-tuned C. Not supported for "global standardisation" with a fixed C, because standardisation alone does not change how the penalty scales with duplicated blocks.

### Round 1 conclusions that change under the new default

1. **Breast-cancer bank gains (E2, E5):** gone. No HNC method, nor the independent ensemble, beats the anchor or the duplicated anchor by more than noise. E5's statement that breast-cancer gains were "fully a probe-scaling artefact" is confirmed.
2. **E2's "random ≈ perturb-restore ≈ 0" at full labels on synthetic:** does not hold under a tuned probe. Random endpoints give +4.0 ± 1.4 points over the anchor. The objective ordering at full labels becomes logdet ≈ residual (+8) > random ≈ cka (+4) > anchor, not logdet ≥ residual > cka > random. Steering is still clearly better than random (+4 points), but the random-direction bank is now a needed control. This agrees with E1, whose tuned probe also gave random banks +0.4 to +5.1 points at full labels.
3. **E2's "logdet ≥ residual":** under f they tie (logdet minus residual +0.1 ± 1.4). Under a, logdet's lead (+1.2 ± 2.9) was not significant either.
4. **HNC versus the independent ensemble at full labels on synthetic:** E2 under a found residual +0.1 ± 1.5 and logdet +1.3 ± 1.7 relative to independent. Under f both are +2.6 (intervals ±2.2 to ±2.3, so they just exclude zero). The wider anchor still matches them (+0.4 ± 1.4 and +0.5 ± 2.0), as E1 found, so the E1 conclusion "full-label gains are matched by a wider single anchor" stands.
5. **64 labels on synthetic:** unchanged. No bank beats the anchor except cka, by a small margin (+0.6 ± 0.3 over the anchor and the duplicated anchor, +0.6 ± 0.2 over random). This agrees with E2's "cka best at low labels" and E5's "cka strong" result. H1 stays unsupported.
6. **E1:** unchanged. E1 already used a tuned probe (variant b), and b and f agree within noise in every cell here.

## Caveats

- One steering setting (step 0.2, tolerance 1e-2, 10 steps, 12 CG steps). The 40-step and CG-50 cells of E2 were not rerun. F1 owns the CG question.
- The random-bank gain under a tuned probe is not explained here. The amplification reading (tuned C reaching 1e4 to exploit differences between nearly identical blocks) is the likely mechanism, but it is untested. It could be checked by adding tiny random noise to anchor copies instead of moving along the curvature null space.
- Variant f's invariance is exact only for exact copies and an L2 penalty. Near-copies, like random endpoints, are not covered, as caveat 2 shows. The optional per-feature ridge variant (e in the brief) is covered by total scaling, which is the per-feature ridge that is duplication-invariant, so no separate variant was run.
- Tuned probes cost about 10 times as much as C = 1 probes (about 0.15 s against 0.02 s per probe at 600 × 80). That cost is small next to embedding construction.
- Breast-cancer has 171 probe rows. With 10 resplits the intervals are ±0.1 to ±1.4 points, which is enough to rule out the round 1 +1.4-point gain but not effects under about half a point.
- Behaviour changes in existing code (no committed result changes):
  - `evaluation.tuned_probe` and `select_c` default to total scaling and the wider C grid. E1's exact numbers need `scaling='block', cs=evaluation.DEFAULT_CS`.
  - `probes.probe(..., c=1.0)` without `scaling` still uses round 1 block scaling and warns, so the frozen round 1 drivers (`h2_pareto`, `h3_pseudotask`, `run_benchmark`, `tabular`, `toy`, `vision`) reproduce their committed numbers. Calling `probe(...)` with no `c` gives the new default.

## Notes for the README

- Probe default (protocol v2): `probes.probe` and `evaluation.tuned_probe` use total-variance scaling and nested-tuned C. Concatenating exact copies of a block cannot change the probe. The round 1 probe is `probe(..., scaling='block', c=1.0)`, and its bank-versus-anchor gains on breast-cancer are an artefact.
- Every bank claim should report paired differences against the anchor, the duplicated anchor, the independent ensemble, the wider anchor and a random-direction bank of the same size. Use `hnc_repr.controls` for these controls. At full labels a tuned probe gives random endpoints about +4 points on synthetic.
- Report novelty on rows disjoint from the steering rows with `hnc_repr.novelty.novelty_report`. In-sample novelty overstates it by 1.3 to 1.8 times for residual steering.
- Run parallel probe sweeps with `OMP_NUM_THREADS=1`.
