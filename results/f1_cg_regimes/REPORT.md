# F1: Reconciling the CG-steps conflict (solver regime map)

## Question

E4 found that 50 CG steps (instead of the default 12) raise held-out novelty by 25 to 40%. E2 found that 50 CG steps lowered both drift and probe gain. Do the two disagree, and which `cg_steps` should be used where?

## Short answer

**Both findings are right, and they are the same effect seen in two regimes.** A better-solved projection always gives more out-of-sample novelty per unit of held-out drift: CG 50 beats CG 12 on that ratio in 71 of 72 paired cells, by a factor of 1.2 to 47. What happens to drift and novelty separately depends on **what limits the step length**, which the tolerance mostly decides:

- **Tolerance binds** (E4's setting: tolerance 1e-4, or 1e-3 with large or many steps). CG 12 steps keep failing the drift check and get halved. The cleaner CG 50 direction passes at full or larger size, so members move further. Drift rises a little (×1.05 to ×1.4) and novelty rises more (×1.3 to ×2.5, up to ×100 at 40 steps and tolerance 1e-3).
- **Tolerance does not bind** (E2's setting: tolerance 1e-2 at 10 steps). Every step is accepted at full size whatever the solver does. The cleaner direction then simply drifts less (×0.08 to ×0.5) and carries less novelty (×0.1 to ×0.65), because the projection has removed the drift-visible part of the gradient.

**But the brief's hypothesis fails for probe gain.** At matched held-out drift, CG 50 gives *lower* tuned-probe gain on synthetic (full labels: −1.4 to −1.9 points for residual, −1.5 to −1.6 for logdet, 4 members, all intervals below zero), the same at 64 labels (0 to −0.3 points), and no difference on breast-cancer, where no setting beats the anchor. Gain falls monotonically with CG budget: 12 > 25 > 50 ≈ 100. The extra novelty a converged projection buys is not linearly useful, and the probe gain that unconverged CG 12 shows comes from the drift-visible directions that the null-space projection is meant to remove.

**Recommendation:** use `cg_steps=50` for any run that claims to follow the soft null space (both regimes). It converges the projection (relative residual 0.1 to 0.3) at about 1.8 times the solver time, and CG 100 changes nothing measurable. Compare solver settings at matched drift, never at matched step size and tolerance. Do not choose `cg_steps` to maximise probe gain: on synthetic, CG 12 wins on that by being a worse projection.

## The two original setups, side by side

| | E4 (`solver_bench`) | E2 (`h2_pareto`, CG-50 sweep) |
|---|---|---|
| members × steps | 2 × 10 | 4 × 10 |
| step size / tolerance | 0.1 / 1e-4 | 0.2 / 1e-2 |
| damping | fixed 1e-3 | fixed 1e-3 |
| solver path | `diagnostics=True` | legacy (no diagnostics) |
| drift reported | held-out teacher MSE (no half), hold-out rows clean + corrupted | same |
| tolerance applies to | half-MSE on the 2 × 256 steering inputs | same |
| novelty reported | `residual_novelty` on source hold-out clean rows | `residual_novelty` on pretraining pool + hold-out (out-of-sample); hold-out-only also stored |
| probe | `probes.probe`, C = 1, single 86/600-row test split | `probes.probe`, C = 1, 10 stratified resplits of the probe pool |

The drift and novelty definitions are the same family; the novelty row sets differ only slightly. The disagreement is not definitional.

## Reproduction

`cg_regimes reproduce` reruns both cells with the original drivers (`solver_bench.run_setting`, `h2_pareto.build_hnc`) and pairs CG 50 against CG 12 by seed (seeds 0 to 4). Every rerun difference matches the committed one exactly (`reproduce.json`, field `committed_diff`).

| cell | dataset | drift, CG 50 − CG 12 | novelty, CG 50 − CG 12 | fixed-C gain, full |
|---|---|---|---|---|
| E4 residual | breast-cancer | +1.6e-5 ± 6.3e-5 | +1.2e-4 ± 3.9e-5 (hold-out) | n/a |
| E4 residual | synthetic | +2.0e-5 ± 4.0e-6 | +2.0e-4 ± 5.8e-5 (hold-out) | n/a |
| E2 residual | breast-cancer | −6.2e-3 ± 2.2e-3 | −5.8e-3 ± 2.7e-3 (oos) | +0.07 ± 0.44 points |
| E2 residual | synthetic | −4.5e-3 ± 9.4e-4 | −1.7e-2 ± 3.6e-3 (oos) | −1.31 ± 1.36 points |
| E2 logdet | breast-cancer | −7.2e-3 ± 3.2e-3 | −3.3e-3 ± 1.5e-4 (oos) | −0.02 ± 0.19 points |
| E2 logdet | synthetic | −6.1e-3 ± 7.3e-4 | −8.2e-3 ± 9.8e-4 (oos) | −1.52 ± 1.52 points |

Signs confirmed: E4 sees drift and novelty rise, E2 sees both fall. In E4's cell CG 12 accepts 88 to 89% of steps with 3.9 to 4.0 backtracks per step; CG 50 accepts 92 to 96% with 2.2 to 3.0. The final CG relative residual drops from 0.92 to 1.12 (CG 12) to 0.08 to 0.21 (CG 50), and the cosine between gradient and projected step drops from 0.90 to 0.94 to 0.76 to 0.83.

## Sweep

- Datasets `synthetic` and `breast-cancer`; seeds 0 to 4; objectives residual and logdet; 4 members built sequentially (the 2-member bank is the prefix); fixed damping 1e-3; `diagnostics=True` on every step.
- Grid: cg_steps {12, 50} × step size {0.05, 0.1, 0.2} × tolerance {1e-4, 1e-3, 1e-2} × continuation steps {10, 40}. CG 25 and 100 only at 10 steps (pruned to keep the run near 2 hours; it took about 1 h 45 min on 4 cores).
- Logged per member: held-out teacher MSE, in-sample, out-of-sample and hold-out-only residual novelty, accepted steps, full-size accepted steps, CG relative residual, projected cosine, restoration iterations, backtracks, solver time.
- Probes: `evaluation.tuned_probe` (nested C over 1e-3 to 1e3), on E2's pooled probe rows with the same 10 stratified 50/50 resplits per seed; full labels and a class-covering 64-label subset.
- Controls on the same splits: anchor, raw linear, raw + anchor, duplicated anchor (k + 1 copies), independent ensemble (anchor + k), wider anchor (embedding 16(k + 1), width 64·sqrt(k + 1)).
- Intervals: mean ± 95% t half-width over 5 seeds of the paired per-seed difference. Ratios are exp(mean log ratio) with the interval of the log ratio.

## Results

### 1. Regime map (CG 50 versus CG 12, 4 members)

Full table: `tables.md`. A selection, residual objective:

| dataset | steps | step | tol | CG 12 full-size steps | drift ratio | novelty ratio (oos) | novelty / drift ratio | regime |
|---|---|---|---|---|---|---|---|---|
| synthetic | 10 | 0.1 | 1e-4 | 3.0 of 10 | 1.09 [1.06, 1.12] | 1.33 [1.29, 1.36] | 1.22 [1.18, 1.26] | both rise (E4) |
| synthetic | 10 | 0.2 | 1e-3 | 4.5 of 10 | 1.09 [1.08, 1.11] | 2.33 [1.90, 2.87] | 2.13 [1.75, 2.60] | both rise (E4) |
| synthetic | 40 | 0.2 | 1e-3 | 4.5 of 40 | 1.19 [1.14, 1.24] | 11.4 [4.6, 27.9] | 9.5 [3.9, 23.3] | both rise (E4) |
| synthetic | 10 | 0.2 | 1e-2 | 10 of 10 | 0.37 [0.32, 0.43] | 0.59 [0.55, 0.64] | 1.59 [1.32, 1.93] | both fall (E2) |
| synthetic | 10 | 0.05 | 1e-2 | 10 of 10 | 0.47 [0.44, 0.51] | 0.63 [0.60, 0.67] | 1.33 [1.28, 1.37] | both fall (E2) |
| synthetic | 40 | 0.1 | 1e-2 | 40 of 40 | 0.37 [0.28, 0.50] | 1.02 [0.78, 1.34] | 2.73 [1.64, 4.53] | drift falls, novelty equal |
| breast-cancer | 10 | 0.1 | 1e-4 | 3.0 of 10 | 1.28 [1.15, 1.44] | 1.61 [1.50, 1.72] | 1.25 [1.11, 1.40] | both rise (E4) |
| breast-cancer | 40 | 0.2 | 1e-3 | 4.7 of 40 | 2.10 [1.69, 2.61] | 99 [66, 150] | 47 [37, 61] | both rise (E4) |
| breast-cancer | 10 | 0.2 | 1e-2 | 10 of 10 | 0.35 [0.27, 0.44] | 0.62 [0.49, 0.79] | 1.80 [1.26, 2.59] | both fall (E2) |

- **Novelty per unit drift** is higher with CG 50 in every cell of the map (71 of 72 intervals above 1, logdet and residual, both datasets, k = 4). The same holds for CG 25 (36 of 36) and CG 100 (35 of 36) against CG 12.
- **Step size is not the regime variable.** E2-like cells occur at step 0.05 as well as 0.2; E4-like cells occur at all three step sizes. What decides it is whether CG 12's steps are cut by the tolerance. Where every CG 12 step is accepted at full size, CG 50 never raises drift (25 cells, drift ratio 0.08 to 0.49). Where CG 12 steps are backtracked, CG 50 accepts more full-size steps and usually moves further. A minority of cells are mixed: when CG 12 is only partly limited (for example tolerance 1e-3 at step 0.1, 9 of 10 full-size steps), CG 50 still drifts less, or drift falls while novelty holds.
- **CG budget scaling.** CG 25 reaches relative residual 0.5 to 1.0 and sits between 12 and 50 on every metric. CG 100 (residual 0.00 to 0.01) is indistinguishable from CG 50 in drift, novelty and probe gain, at 4.8 times CG 12's solver time against 1.8 times for CG 50.

### 2. Matched drift (per-seed fronts over all step sizes, tolerances and lengths)

For each seed and CG budget, the best value reached at or below a given held-out drift, interpolated in log drift, then paired by seed. Only drifts inside both fronts are compared. The fronts take the best config per seed, so they are optimistic in the same way for both budgets.

Out-of-sample novelty, CG 50 minus CG 12, 4 members (×1e-3):

| dataset | objective | drift 1e-3.5 | 1e-3 | 1e-2.5 | 1e-2 |
|---|---|---|---|---|---|
| synthetic | residual | +0.34 ± 0.20 | +5.7 ± 5.8 | +237 ± 154 | - |
| synthetic | logdet | +0.82 ± 0.59 | +3.9 ± 1.7 | +14.3 ± 4.7 | +36.0 ± 11.0 |
| breast-cancer | residual | +0.34 ± 0.30 (3 seeds) | +1.7 ± 2.8 | +45 ± 74 | - |
| breast-cancer | logdet | +0.10 ± 0.14 (4 seeds) | +1.2 ± 0.6 | +10.2 ± 4.2 | +49 ± 16 |

Tuned-probe gain over anchor, CG 50 minus CG 12, 4 members (points):

| dataset | objective | labels | drift 1e-3.5 | 1e-3 | 1e-2.5 | 1e-2 |
|---|---|---|---|---|---|---|
| synthetic | residual | full | −1.53 ± 1.10 | −1.44 ± 1.37 | −1.88 ± 1.20 | - |
| synthetic | logdet | full | −1.48 ± 1.66 | −1.48 ± 1.24 | −1.61 ± 1.02 | −1.63 ± 1.05 |
| synthetic | residual | 64 | −0.02 ± 0.07 | −0.03 ± 0.07 | +0.45 ± 0.98 | - |
| synthetic | logdet | 64 | −0.24 ± 0.21 | −0.24 ± 0.21 | −0.26 ± 0.18 | −0.20 ± 0.15 |
| breast-cancer | residual | full | −0.00 ± 0.29 | −0.06 ± 0.16 | +0.02 ± 0.27 | - |
| breast-cancer | logdet | full | −0.06 ± 0.10 | −0.01 ± 0.10 | +0.00 ± 0.11 | +0.09 ± 0.19 |

With 2 members the picture is the same (synthetic full labels: residual −1.7 to −1.8 points, logdet −2.8 to −3.3 points; breast-cancer and 64 labels within ±0.1). Duplicated-anchor gain is zero under the tuned probe (−0.03 to +0.14 points), so these differences are not the E2/E5 block-scaling artefact; differences against the duplicated anchor and the independent ensemble are in `tables.md`.

Plots: `front_gain_full.png`, `front_gain_l64.png`, `front_novelty_out_of_sample.png` (colour = CG budget, circle = 10 steps, triangle = 40 steps, marker size = step size, line = front). On synthetic, the full-label gain fronts are ordered CG 12 > 25 > 50 ≈ 100 at every drift.

### 3. Why probe gain does not follow drift or novelty

On synthetic, tuned-probe gain is already +7.4 points at the smallest drift reached (about 2e-4, step 0.05, tolerance 1e-4) and rises only to +8.2 at drift 7e-3. `cg_regimes scaling` shrinks every member toward the anchor, z_a + ε(z_m − z_a), and re-probes (residual, step 0.05, tolerance 1e-4, 10 steps, seeds 0 to 4, `probe_scaling.json`):

| dataset | CG | relative embedding change | ε = 1 | ε = 0.3 | ε = 0.1 | ε = 0.01 | median chosen C at ε ≥ 0.1 |
|---|---|---|---|---|---|---|---|
| synthetic | 12 | 0.027 | +7.49 ± 1.27 | +5.23 ± 1.24 | +1.63 ± 0.72 | +0.06 ± 0.13 | 1000 (grid maximum) |
| synthetic | 50 | 0.036 | +5.84 ± 1.49 | +4.68 ± 1.39 | +2.04 ± 1.00 | +0.06 ± 0.13 | 1000 |
| breast-cancer | 12 | 0.026 | +0.19 ± 0.19 | +0.12 ± 0.29 | +0.09 ± 0.33 | +0.09 ± 0.33 | 10 |
| breast-cancer | 50 | 0.049 | +0.05 ± 0.33 | +0.02 ± 0.31 | +0.09 ± 0.33 | +0.09 ± 0.33 | 10 |

The synthetic gain comes from small member-minus-anchor differences (about 3% of the embedding norm) that the tuned probe reads by choosing the weakest regularisation on the grid. They are real held-out information, not an artefact of duplication, but their size is set by how far the embedding moves, not by teacher drift. CG 50 moves the embedding more (0.036 versus 0.027) at the same drift, yet those differences are less useful: the directions the converged projection keeps are, by construction, the ones the decoder cannot see, and on this table they also carry less label information.

### 4. Controls (tuned probe, minus anchor, points)

| dataset | raw | raw + anchor | duplicate (4) | independent (4) | wide (4) |
|---|---|---|---|---|---|
| synthetic, full | +4.45 ± 0.89 | +5.55 ± 1.18 | +0.07 ± 0.12 | +5.51 ± 1.08 | +7.64 ± 1.54 |
| synthetic, 64 | +0.59 ± 1.24 | +0.72 ± 0.77 | −0.03 ± 0.30 | +0.51 ± 0.64 | −0.06 ± 0.97 |
| breast-cancer, full | +0.51 ± 0.74 | +0.67 ± 0.49 | +0.09 ± 0.33 | +0.47 ± 0.35 | +0.30 ± 0.86 |
| breast-cancer, 64 | +0.53 ± 1.49 | +0.58 ± 0.96 | −0.21 ± 0.39 | +0.21 ± 0.37 | +0.28 ± 0.49 |

The best HNC cells on synthetic at full labels (CG 12, +7.8 to +8.5 points) beat the independent ensemble and roughly tie the wider anchor; with CG 50 they fall to +6.3 to +7.2, below the wider anchor (−0.4 to −2.1 points). No HNC cell beats any control on breast-cancer or at 64 labels.

## Verdict

- **Which finding holds where.** E4's finding (more CG steps, more novelty, slightly more drift) holds wherever the drift tolerance limits the accepted step: tolerance 1e-4 everywhere, tolerance 1e-3 at step 0.2 or 40 steps, tolerance 1e-2 only at 40 steps of 0.2. E2's finding (less drift, less novelty and gain) holds where every step is accepted at full size: tolerance 1e-2 at 10 steps, and tolerance 1e-3 with small steps. Step size alone does not decide the regime.
- **Hypothesis.** Half supported. Novelty per unit drift is better with CG 50 in both regimes, as predicted. Probe gain per unit drift is not: at matched drift CG 50 is 1.4 to 1.9 points worse on synthetic at full labels, slightly worse or tied at 64 labels, and tied on breast-cancer.
- **Recommended `cg_steps`.** 50 for both small-step and large-step use whenever the run is meant to stay in the soft null space; CG 25 still leaves the projection half-solved, and 100 adds cost with no change. If a result depends on CG 12 (for example the synthetic gains in E1, E2 and E5), report it as "truncated projection" and check it at CG 50 and matched drift.

## Caveats

- One MLP family (hidden 64, embedding 16), 300-step anchor whose mask head is at the majority rate, 2 datasets. F3's stronger anchor may change how much label information the drift-visible directions carry.
- Matched-drift fronts pick the best config per seed and budget on the same seeds that report it; this is optimistic, but equally so for both budgets, and the paired direction matches the per-cell comparisons (CG 50 lowers synthetic full-label gain in all 36 synthetic cells, with intervals below zero in 23).
- Novelty ratios above ×10 occur where CG 12's novelty is near zero (many backtracked steps); read them as "CG 12 stalled", not as a size estimate.
- The tuned probe chooses C = 1000, the top of `DEFAULT_CS`, for the synthetic HNC banks, so a wider C grid could raise those gains further. This is F2's territory; it is reported here because it explains the flat gain-versus-drift fronts.
- Probe numbers use the tuned probe; they are not comparable with E2's fixed-C tables. Wall times come from 4 single-threaded processes on a shared CPU.
- `core.py` was not changed: `diagnostics=True` already logs everything this brief asks for, including the projected cosine.

## Notes for the README

- E2 and E4 do not disagree. More CG steps always buy more novelty per unit drift. With a binding tolerance this shows up as more movement (E4); with a loose tolerance, as less drift and less novelty at the same step size (E2). Compare solver settings at matched drift.
- Use `cg_steps=50` with `diagnostics=True` for steering runs and check `cg_relative_residual` (about 0.1 to 0.3 at CG 50, about 1 at CG 12). CG 100 changes nothing.
- On synthetic, a converged projection lowers tuned-probe gain at matched drift by about 1.5 points; the gain in the CG 12 runs comes from the drift-visible part of the step.
- The tuned probe reads 3%-sized member-minus-anchor differences by choosing C = 1000; gain therefore tracks embedding movement, not drift.

## Files

- `reproduce.json`: rerun of E4's and E2's CG cells with their own drivers, paired by seed, next to the committed numbers.
- `raw/`: one JSON per (dataset, seed, objective, CG budget) with per-member diagnostics and tuned-probe scores for banks of 2 and 4; `*_controls.json` holds the control scores and pretraining times.
- `summary.json`: per-cell summaries, regime maps (CG 25, 50, 100 versus 12), matched-drift comparisons and control summaries. `tables.md`: the generated tables.
- `probe_scaling.json`: the shrink-toward-anchor probe check.
- `front_*.png`: drift versus gain and novelty plots.
- Code: `hnc_repr/experiments/cg_regimes.py`; tests: `tests/test_cg_regimes.py`.

Run it with:

```
python -m hnc_repr.experiments.cg_regimes reproduce --out results/f1_cg_regimes
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.cg_regimes run --out results/f1_cg_regimes --workers 4
python -m hnc_repr.experiments.cg_regimes analyze --out results/f1_cg_regimes
python -m hnc_repr.experiments.cg_regimes scaling --out results/f1_cg_regimes
```

Set `OMP_NUM_THREADS=1` (and the BLAS equivalents): the nested-tuned probes otherwise oversubscribe the CPU and the sweep runs several times slower.
