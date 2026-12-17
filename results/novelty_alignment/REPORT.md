# Novelty alignment: where does HNC novelty point?

## Plain-language answer

Earlier rounds measured how *much* new representation a continuation walk creates. This experiment measures which way it *points*: how much of a member's anchor-residual features line up with downstream targets, on held-out rows, corrected for chance.

- **The useful part of the novelty appears in the first few steps and never grows.** On the synthetic tables, the residual's alignment with label-relevant targets is already at its highest at step 5 (the earliest checkpoint), stays flat to step 25 to 50, then slowly falls. Probe gain follows it. K4's "peak at step 25" was its first checkpoint; with earlier checkpoints the gain is flat from step 5 to 25 and falls after that. There is no early phase in which task-aligned directions are amplified.
- **Longer walks do reallocate capacity, but in a specific way.** As a residual walk goes on, the member's whole representation becomes *less* aligned with the targets the anchor already encodes (−0.10 to −0.17 in alignment by step 100 to 500 on synthetic, −0.15 on adult), while its alignment with label-irrelevant targets stays at zero. The walk spends variance on directions that match none of the targets measured, which dilutes the directions that mattered. Label-steered and random walks at the same drift do not do this. This is the part of Codex's prediction that holds, and it explains the decline after step 25.
- **Orientation predicts probe gain better than magnitude.** Across all members (all walks, checkpoints and independent anchors), residual alignment correlates with (anchor + member) probe gain at Spearman +0.49 to +0.74 on the synthetic tables and K2's world, while the magnitude measure used so far (1 − affine R²) correlates at −0.37 to +0.35. On adult nothing predicts gain well (gains are ≤0.5 points).
- **Residual-novelty steering is task-agnostic.** In K2's world, where the anchor discards known factors, the residual walk's alignment with discarded factors is barely above a drift-matched random walk or an independent anchor (0.031 vs 0.026) and stays flat for 100 steps. Objectives that point at the discarded information (round 4's reconstruction objective and the labelled oracle) start higher and keep rising (0.035 → 0.042 and 0.035 → 0.051), and their probe gain keeps rising to step 100. Whether a long walk helps depends on where the objective points, not on how far the walk goes.

**Verdict.** The step-25 peak is explained, mostly as Codex predicted: early moves already carry all the task-aligned novelty the residual objective will find, and later moves add task-irrelevant variance that dilutes what was there. The cause is the objective (residual novelty does not care about tasks), not the walk length. This adds to the round 4 conclusion: HNC novelty is only as useful as the direction its objective chooses, and the label-free objective that we used for most experiments chooses a random-like direction on real tables.

## Measure

For a member Z_m and its anchor Z_a on held-out probe-pool rows:

1. Fit Z_m ≈ Z_a W + b by least squares on a random half of the rows; on the other half (at most 1,000 rows) form the residual R = Z_m − (Z_a W + b). This is the "residual feature kernel" K_R = R Rᵀ.
2. Centred kernel-target alignment A(K, y) = ⟨HKH, H yyᵀ H⟩_F / (‖HKH‖_F ‖H yyᵀ H‖_F), with y a standardised column (regression) or centred one-hot block (classification). For linear kernels it is computed in feature space.
3. Permutation adjustment: 200 row shuffles of y; we report the excess (A − null mean), z and percentile. Values are averaged over 3 random fit/eval splits.

Four kernels are reported (`hnc_repr/alignment.py`):

- **linear** (K_R = RRᵀ): variance-weighted. Small for any target that lives in low-variance directions.
- **whitened** (projection onto R's column space): how much of y the residual subspace can express linearly, whatever the variance of each direction. Close to a chance-corrected in-sample R² of y on R. This is the main measure below because K2's discarded factors and synthetic's interaction term sit in low-variance directions.
- **RBF** on R (median bandwidth), and the linear kernel against y with the anchor-predictable part removed (cross-fitted ridge) ("perp").

For reference we also report the anchor's own alignment and the whole member's alignment minus the anchor's.

## Setup

- **Code.** `hnc_repr/alignment.py`, driver `hnc_repr/experiments/novelty_alignment.py` (`anchors | walks | measure | analyze`), report `hnc_repr/experiments/novelty_alignment_report.py`, tests `tests/test_alignment.py` (8). `walks.run_walk` gained an optional custom objective.
- **Tables arm (K4 setups).** `small-synthetic`, `strong-synthetic`, `strong-adult`, K4 anchors and solver (fixed damping 1e-2, CG 50, drift acceptance, tolerance 1e-3). Walks: residual novelty at step 0.1 (K4), label readout steering at step 0.1 on the 256 steering rows (labelled positive control), and a random walk at step 1.0 (K4's step 0.1 random walks barely move; step 1.0 matches the steered walks' held-out drift within about 1.5×). 500 steps (small) or 250 (strong). Checkpoints 5, 10, 25, 50, 100, 175, 250, 500.
- **Tasks (tables).** Synthetic: the label, its components x0·x1, sin(x2), x3 (label-relevant) and x4·x5, x4² (label-irrelevant controls). Adult: the label, sex, married, age (input columns) and log fnlwgt (a column excluded from the inputs).
- **K2 arm.** K2's latent-factor world, supervised anchor A preserving 4 source logits, K2 solver, 100 steps, checkpoints 2 to 100. Walks: random, residual, `recon_resid` (round 4 label-free reconstruction), `readout_s2` (K2 labelled steering) and the s2/s3/s4 oracle (round 4). Tasks: s1 (preserved) and s2, s3, s4, s2·s3 (discarded).
- **References.** Two independently trained anchors per seed, scored as members.
- **Probes.** (anchor + member) minus anchor on 5 paired resplits, full labels and 64 labels: protocol v2 tuned logistic probe for binary tasks, one-hot ridge classifier for s4, clipped tuned ridge for regression (R² × 100).
- **Statistics.** 3 seeds; 95 % t-intervals over seeds. Correlations are Spearman across all members (walk checkpoints and independent anchors, all seeds) within a task, averaged over tasks.
- **Cost.** About 1 hour of walks and 20 minutes of measurement on 4 cores.

## Results

Full per-task tables are in `tables.md`; `summary.json` has the peak steps and correlations. Figures: `alignment_by_step.png` (residual walks: residual subspace alignment, member-minus-anchor alignment and probe gain by step) and `alignment_vs_gain.png`.

### 1. Residual subspace alignment by step (whitened, excess over null; mean over task group)

| setup | walk | step 5 (K2: 2) | 25 | 100 | last | independent anchor |
|---|---|---|---|---|---|---|
| small-synthetic | residual, label-relevant | 0.030 ± 0.014 | 0.028 ± 0.011 | 0.018 ± 0.028 | 0.011 ± 0.008 (500) | 0.022 |
| small-synthetic | residual, label-irrelevant | 0.015 | 0.016 | 0.019 | 0.013 | 0.018 |
| small-synthetic | label-steered, label-relevant | 0.048 | 0.045 | 0.042 | 0.032 | |
| small-synthetic | random, label-relevant | 0.019 | 0.019 | 0.013 | 0.015 | |
| strong-synthetic | residual, label-relevant | 0.037 ± 0.005 | 0.037 ± 0.009 | 0.032 ± 0.014 | 0.025 ± 0.011 (250) | 0.021 |
| strong-synthetic | residual, label-irrelevant | 0.006 | 0.006 | 0.008 | 0.008 | 0.015 |
| strong-synthetic | label-steered, label-relevant | 0.048 | 0.047 | 0.042 | 0.039 | |
| strong-synthetic | random, label-relevant | 0.016 | 0.022 | 0.013 | 0.013 | |
| strong-adult | residual, label | 0.011 | 0.011 | 0.012 | 0.011 (250) | 0.007 |
| strong-adult | label-steered, label | 0.017 | 0.016 | 0.011 | 0.010 | |
| strong-adult | random, label | 0.005 | 0.009 | 0.006 | 0.006 | |
| k2-world | residual, discarded | 0.031 ± 0.006 | 0.030 | 0.028 ± 0.011 (100) | 0.028 | 0.026 |
| k2-world | random, discarded | 0.026 | 0.026 | 0.024 | 0.024 | |
| k2-world | recon_resid, discarded | 0.035 | 0.042 | 0.042 | 0.042 | |
| k2-world | oracle (labelled), discarded | 0.035 | 0.047 | 0.051 | 0.051 | |

On the synthetic tables the residual walk does find label-relevant novelty (above the irrelevant controls and above an independent anchor), and most of it is the x0·x1 interaction the anchor lacks (anchor alignment with x0·x1 ≈ 0). It is all there at step 5. In K2's world and on adult the residual walk sits near the random-walk and independent-anchor level.

### 2. Long walks dilute what the anchor already had

Whole-member alignment minus anchor alignment (linear kernel), residual walks:

| setup | targets | step 25 | step 100 | last |
|---|---|---|---|---|
| small-synthetic | label-relevant | −0.016 | −0.100 ± 0.053 | −0.172 ± 0.065 (500) |
| small-synthetic | label-irrelevant | 0.000 | −0.001 | −0.003 |
| strong-synthetic | label-relevant | −0.022 ± 0.014 | −0.099 ± 0.024 | −0.156 ± 0.015 (250) |
| strong-synthetic | label-irrelevant | 0.001 | 0.000 | −0.002 |
| strong-adult | label | −0.021 ± 0.010 | −0.088 | −0.146 (250) |
| strong-adult | other | −0.039 | −0.152 | −0.225 |

Label-steered and random walks stay within ±0.01 at every step. The anchor's directions for the label, sin(x2) and x3 lose their share of the member's variance (for example sin(x2) and x3 fall by 0.26 and 0.29 on strong-synthetic at step 250) to new variance that no measured target, relevant or irrelevant, aligns with. In linear-head anchors this is K4's head-rank collapse into an output-invisible coordinate; on MLP-head anchors it is the distributed change K4 saw, and it is equally task-irrelevant.

### 3. Probe gain by step (full labels, points; 64 labels never shows a gain on real tables)

| setup, task | walk | 5 | 10 | 25 | 50 | 100 | last |
|---|---|---|---|---|---|---|---|
| strong-synthetic, label | residual | +4.2 ± 0.6 | +4.0 | +4.0 ± 1.5 | +3.6 | +2.8 | +1.3 ± 4.6 (250) |
| strong-synthetic, label | label-steered | +7.8 | +8.2 | +8.2 | +7.6 | +6.8 | +6.0 |
| strong-synthetic, label | random | +0.9 | +1.0 | +1.9 | +1.1 | −0.1 | +0.8 |
| small-synthetic, label | residual | +4.1 | +4.1 | +3.4 | +2.2 | +1.1 | +0.7 (500) |
| strong-adult, label | residual | +0.4 | +0.5 | +0.4 | +0.5 | +0.3 | +0.5 |
| k2-world, s2 | residual | +23.1 (2) | +23.4 | +23.9 | +26.1 | +24.5 | |
| k2-world, s2 | random | +3.3 (2) | +15.9 | +15.2 | | +21.3 | |
| k2-world, s2 | recon_resid | +30.1 (2) | +37.1 | +40.5 | | +42.2 | |

The table gain is flat from step 5 to step 25 and falls after that (Spearman of step with gain −1.00 for strong-synthetic label and x0·x1). The K4 "peak at 25" is the start of this plateau. In K2's world, where the residual walk's alignment does not fall, its gain does not fall either.

### 4. Does alignment predict probe gain?

Spearman across members, within task, averaged over tasks:

| predictor | small-synthetic | strong-synthetic | strong-adult | k2-world |
|---|---|---|---|---|
| residual subspace alignment (whitened) | **+0.74** | **+0.49** | +0.20 | **+0.67** |
| residual alignment (linear) | +0.67 | +0.36 | −0.04 | +0.52 |
| residual alignment (RBF) | +0.73 | +0.43 | +0.12 | +0.53 |
| residual alignment with the anchor-residualised target | +0.73 | +0.50 | −0.05 | +0.55 |
| whole-member alignment | +0.36 | +0.14 | −0.03 | +0.11 |
| novelty magnitude (1 − affine R²) | −0.37 | −0.19 | +0.35 | +0.35 |

At 64 labels: whitened +0.15, +0.04, +0.08, +0.51; linear +0.25, +0.28, +0.22, +0.44. Orientation is a much better predictor than magnitude at full labels on synthetic and K2. On adult the gains are within ±1 point and noisy, and nothing predicts them.

## Answer to the prediction

> Early continuation moves amplify some existing task-aligned directions, while longer walks progressively allocate representational capacity to task-irrelevant directions.

- **First half: not supported.** No amplification phase is visible. The residual's task alignment is at its maximum by step 5 and the member's alignment with the anchor's task directions never rises above the anchor's (on the tables, member − anchor ≤ 0 at every checkpoint of every residual walk). The early gain comes from a small amount of *new* label-relevant structure (mostly the x0·x1 interaction on synthetic), not from amplifying directions the anchor had.
- **Second half: supported.** Longer residual walks shift the member's variance into directions aligned with no measured target, both label-relevant targets the anchor already encoded and label-irrelevant controls lose share or stay at zero, and the small new task-aligned part decays slowly. Probe gain tracks this. Walks steered by a task-pointing objective (labels, or K2's reconstruction objective) do not show the decline.

## Caveats

- 3 seeds, scouting. One real table (adult) besides synthetic. Many single-task intervals are wide; the group means and correlations are steadier.
- Target sets are chosen by us. "Task-irrelevant" means "aligned with none of these targets"; the new directions could align with a target we did not test.
- The random walk used step 1.0 to match drift on the tables; in K2 it used K2's step, so its drift is lower at early checkpoints (step 2: 0.01 vs 0.11).
- Linear-kernel alignment is variance-weighted and can be near zero for targets a probe reads well (K2 anchor: s2 alignment 0.004, probe R² 0.48). Use the whitened version for "can the residual express y".
- Probes are cheaper than K4's (ridge for regression and multiclass, tuned logistic for binary; 5 resplits), so absolute gains differ slightly from K4.
