# E4: Solver diagnostics and scaled damping

## Question

Does scaling the Gauss–Newton damping to the top curvature eigenvalue ("relative damping", estimated by power iteration) give more accepted continuation steps per unit wall time and lower held-out drift than the fixed damping of 1e-3, across seeds and objectives? And what are CG and restoration actually doing in the current solver?

## Short answer

**The hypothesis is not supported.** Relative damping costs about 30% more solver time (power iteration) and gives no gain in accepted steps per second and no consistent drift reduction. The top Gauss–Newton eigenvalue of these MLPs is between 1.5 and 3.5 on every seed and both widths, so relative damping 1e-3 is just fixed damping of about 2e-3 to 3e-3.

**The more important finding is that the default projection is not being solved.** With the default 12 CG steps and damping 1e-3, the final CG relative residual is about 1 (median 0.9 to 1.2), so the "projected" direction is a truncated Krylov polynomial of the gradient, not a soft null-space projection. Restoration then does most of the work and takes 60 to 75% of solver time. Giving CG enough iterations (50 to 100) reaches residuals of 0.01 to 0.2 at damping 1e-3, raises the accept rate to 0.96 to 1.0, cuts restoration time by half or more, and raises held-out residual novelty by 35 to 40% (breast-cancer) and 25 to 30% (synthetic), at a 5 to 11% increase in held-out drift and 1.4 to 2.2 times the solver time.

Jacobi preconditioning with a Hutchinson estimate of the Gauss–Newton diagonal does not help: it changes the direction found by a truncated solve but does not converge the solve faster.

## Setup

- Code: `hnc_repr/core.py` (new optional arguments, see below), `hnc_repr/experiments/solver_bench.py` (driver), `hnc_repr/experiments/solver_report.py` (tables), `tests/test_core_diagnostics.py`.
- Pipeline: the tabular pilot unchanged (pretraining 300 steps, embedding 16, steering rows 256, step size 0.1, tolerance 1e-4, corruption 0.3, residual-novelty or random objective). Members 2, steps 10 per member (20 continuation steps per run). Seeds 0 to 4. Datasets `synthetic` and `breast-cancer`.
- Pairing: for each dataset and seed, every solver setting starts from the same anchor, the same steering rows and corruption draws, and the same random ascent directions (power iteration and diagonal probes draw from a separate generator), so differences between settings are paired by seed.
- Settings: fixed damping 1e-4, 1e-3, 1e-2; relative damping 1e-3, 1e-2, 1e-1 of the top eigenvalue (8 warm-started power iterations per step); each with and without Jacobi preconditioning (4 Rademacher VJP probes). Default CG budget 12 steps, as in the pilot CLI. Extra runs at 25, 50 and 100 CG steps for the residual objective.
- Widths: hidden width 64 (8,204 parameters, the pilot default) for the full grid; width 256 (78,860 parameters) for the residual objective, for profiling. The brief says "embedding width 64 and 256"; the pilot's embedding is 16, so this uses the hidden width, which is what drives the parameter count.
- Metrics per run: accept rate over the 20 steps; accepted steps per second of solver wall time; held-out teacher MSE (drift) on independent clean plus corrupted rows; held-out residual novelty of each new member against earlier members on independent rows (and in-sample on steering rows); CG iterations and final relative residual; restoration iterations; backtracking; time in gradient, power iteration, preconditioner, JVP, VJP, CG and restoration; probe accuracy of anchor plus members (fixed C = 1).
- Hardware: CPU, one torch thread per process, 4 processes in parallel, so wall times carry some contention noise. Intervals below are mean ± 95% t half-width across 5 seeds of the paired difference.

## Results

### 1. Fixed versus relative damping at the default CG budget (12 steps, width 64, residual objective)

Paired difference, setting minus fixed 1e-3:

| dataset | setting | accepted / s | held-out drift | held-out novelty | solver time (s) |
|---|---|---|---|---|---|
| breast-cancer | relative 1e-3 | −1.5 ± 5.0 | −1.9e-7 ± 6.5e-6 | −4.5e-6 ± 6.4e-6 | +0.25 ± 0.80 |
| breast-cancer | relative 1e-2 | −3.9 ± 6.1 | −2.9e-5 ± 6.2e-5 | −3.4e-5 ± 2.1e-5 | +0.77 ± 1.15 |
| breast-cancer | relative 1e-1 | −2.3 ± 8.0 | −5.2e-5 ± 9.8e-5 | −5.4e-5 ± 1.8e-5 | +0.44 ± 1.88 |
| synthetic | relative 1e-3 | −1.2 ± 3.7 | −9.8e-7 ± 2.6e-6 | −6.8e-6 ± 1.2e-5 | +0.52 ± 1.10 |
| synthetic | relative 1e-2 | −5.5 ± 4.5 | −7.3e-6 ± 5.6e-6 | −8.1e-5 ± 3.6e-5 | +2.14 ± 1.45 |
| synthetic | relative 1e-1 | −3.7 ± 5.6 | −9.5e-6 ± 7.2e-6 | −1.3e-4 ± 5.5e-5 | +1.13 ± 1.54 |

Baseline (fixed 1e-3) means: breast-cancer 0.88 accept rate, 9.7 accepted/s, drift 2.7e-4, novelty 3.1e-4; synthetic 0.89, 7.8 accepted/s, drift 1.8e-4, novelty 7.5e-4.

Larger relative damping lowers drift slightly but lowers novelty by more, and it never raises accepted steps per second. With the random objective every setting accepts every step, and relative damping is 7 to 8 accepted/s slower purely because of power iteration (tables in `tables_w64.md`).

Top eigenvalue estimates (median over steps, relative 1e-2 runs): breast-cancer 1.8 to 3.4, synthetic 1.5 to 2.2 at width 64; breast-cancer 2.0 to 3.6, synthetic 1.5 to 2.1 at width 256. Within a member's 10 steps it moves by under 5% (for example 3.36 to 3.21; `steps_example_breast-cancer_s0_cg50.json`), so re-estimating it every step is wasted work.

### 2. CG budget is the real lever (width 64, residual objective)

Paired difference against the pilot default (fixed 1e-3, 12 CG steps):

| dataset | run | accept rate | held-out novelty | held-out drift | solver time (s) |
|---|---|---|---|---|---|
| breast-cancer | fixed 1e-3, CG 25 | +0.01 ± 0.34 | +6.0e-5 ± 4.9e-6 | +1.3e-6 ± 7.0e-5 | +0.37 ± 1.67 |
| breast-cancer | fixed 1e-3, CG 50 | +0.08 ± 0.16 | +1.2e-4 ± 3.9e-5 | +1.6e-5 ± 6.3e-5 | +0.90 ± 0.91 |
| breast-cancer | fixed 1e-3, CG 100 | +0.12 ± 0.24 | +1.3e-4 ± 3.7e-5 | +1.3e-5 ± 6.2e-5 | +2.31 ± 1.01 |
| breast-cancer | fixed 1e-4, CG 100 | +0.12 ± 0.24 | +2.9e-4 ± 1.2e-4 | +1.7e-5 ± 2.7e-5 | +2.02 ± 1.39 |
| breast-cancer | relative 1e-3, CG 50 | −0.01 ± 0.14 | +5.5e-5 ± 1.1e-5 | +4.8e-6 ± 3.3e-5 | +1.65 ± 0.78 |
| synthetic | fixed 1e-3, CG 25 | −0.13 ± 0.30 | +1.5e-4 ± 6.6e-5 | +1.7e-5 ± 8.8e-6 | +1.01 ± 1.47 |
| synthetic | fixed 1e-3, CG 50 | +0.03 ± 0.20 | +2.0e-4 ± 5.8e-5 | +2.0e-5 ± 3.9e-6 | +1.32 ± 0.99 |
| synthetic | fixed 1e-3, CG 100 | +0.08 ± 0.24 | +2.1e-4 ± 6.6e-5 | +2.0e-5 ± 3.6e-6 | +3.13 ± 1.43 |
| synthetic | fixed 1e-4, CG 100 | +0.11 ± 0.19 | +7.0e-4 ± 1.1e-4 | +5.7e-5 ± 3.0e-5 | +2.57 ± 0.96 |
| synthetic | relative 1e-3, CG 50 | +0.11 ± 0.19 | +1.3e-4 ± 4.7e-5 | +1.1e-5 ± 5.0e-6 | +1.43 ± 0.99 |

Median final CG relative residual at fixed 1e-3: 1.1 (CG 12), 0.67 (CG 25), 0.21 (CG 50), 0.011 (CG 100) on breast-cancer; 0.92, 0.46, 0.08, 0.003 on synthetic. At fixed 1e-4 it stays above 0.38 even with 100 steps (condition number about 1 + 3e4). At 100 CG steps restoration falls from 1.6 s to 0.75 s (breast-cancer) and from 1.8 s to 1.1 s (synthetic) per run, and the accept rate is 0.97 to 1.0.

Novelty gains are significant on both datasets; drift rises by about 5 to 11% of its value and stays well inside the tolerance used on steering rows. The novelty gain per extra second is largest at 25 to 50 CG steps.

### 3. Jacobi preconditioning

At the default 12 steps, Jacobi changes the direction (mean cosine to the raw gradient falls from 0.90 to 0.74 at fixed 1e-3) and on synthetic raises novelty (+9.3e-5 ± 4.0e-5) together with drift (+1.1e-5 ± 8.4e-6), but on breast-cancer neither is significant. At 100 steps it converges more slowly than plain CG (median residual 0.15 versus 0.011 at fixed 1e-3), because the noisy 4-probe diagonal is a poor model of this operator. It costs 5 to 8% of solver time. Not recommended.

### 4. Profile (share of solver wall time, residual objective, 12 CG steps)

| width | dataset | setting | solver s / run | CG | of which JVP / VJP | restoration | power iteration |
|---|---|---|---|---|---|---|---|
| 64 | breast-cancer | fixed 1e-3 | 2.15 | 22% | about 2 : 1 | 74% | 0% |
| 64 | breast-cancer | relative 1e-2 | 2.92 | 15% | about 2 : 1 | 72% | 11% |
| 256 | breast-cancer | fixed 1e-3 | 4.24 | 22% | about 3 : 2 | 76% | 0% |
| 256 | breast-cancer | relative 1e-3 | 4.41 | 21% | about 3 : 2 | 63% | 14% |
| 256 | synthetic | fixed 1e-3 | 4.37 | 35% | about 3 : 2 | 63% | 0% |

Gradient of the objective is 1 to 2% everywhere. JVP (forward mode, recomputing the forward pass each product) costs more than the VJP pullback, which reuses the stored forward pass. Going from 8k to 79k parameters only doubles solver time, because the 512-row forward passes dominate at this size. At 100 CG steps the split inverts: CG takes about 80 to 90% and restoration 7 to 20%. Full per-setting profiles are in `tables_w64.md` and `tables_w256.md`.

### 5. Probe accuracy (context only)

Probe accuracy of anchor plus 2 members is identical across solver settings to three decimals (for example breast-cancer 0.928 for every setting). Every endpoint stays within about 2% relative weight distance and novelty fractions of 3e-4 to 1.5e-3, so solver settings do not move downstream probes at this drift tolerance. HNC ensemble minus anchor: breast-cancer +0.007 ± 0.017, synthetic +0.006 ± 0.011; HNC ensemble minus independent ensemble: breast-cancer −0.005 ± 0.008, synthetic −0.003 ± 0.012 (fixed 1e-3, residual). None is significant. On breast-cancer the random objective gives exactly the same probe accuracy as residual steering, which suggests the small "ensemble" gain there comes from the probe's block scaling of duplicated features, not from new information; worth a control in E1.

## Recommended default

For steering runs:

- Keep fixed damping 1e-3 (or equivalently `relative_damping=5e-4` when moving to models whose curvature scale is unknown; the eigenvalue only needs estimating once per member).
- Raise `cg_steps` from 12 to 50, and log `cg_relative_residual`; treat residuals above about 0.3 as an unconverged projection.
- No Jacobi preconditioning.
- Pass `diagnostics=True` in experiment drivers so every step logs CG, restoration and timing.

The pilot CLI default (`--cg-steps 12`) lives in the frozen `tabular.py`; I did not change it. Note for the README merge: "the default 12 CG steps do not converge the damped projection (relative residual about 1); use 50 for steering experiments."

## What changed in `core.py`

All additions are optional keyword arguments. With default arguments `continuation_step` runs the original code path verbatim (`_continuation_step_legacy`), and I checked that `python -m hnc_repr.tabular --dataset breast-cancer --members 2 --steps 5 --no-independent` produces a byte-identical JSON report before and after the change. The 6 original tests pass unchanged.

- `cg(..., preconditioner=None, info=None)`: optional preconditioned CG and an info dict with `cg_iterations` and `cg_relative_residual`.
- `soft_project(..., preconditioner=None, info=None, rtol=1e-5)`: Jacobi preconditioning from a Gauss–Newton diagonal; JVP, VJP and CG timing.
- `top_eigenvalue(output, theta, iterations, generator, start)`: power iteration on J^T J / n, warm-startable.
- `gauss_newton_diagonal(output, theta, probes, generator)`: Hutchinson estimate of diag(J^T J / n) from VJPs.
- `continuation_step(..., relative_damping=None, power_iterations=8, precondition=None, diagonal_probes=4, diagnostics=False, state=None)`: info gains `damping`, `top_eigenvalue`, `cg_iterations`, `cg_relative_residual`, `projected_cosine`, `restore_iterations`, `backtracks`, `line_search_halvings`, and the `time_*` and `wall_time` fields.

## Caveats

- With `diagnostics=True` and fixed damping the matrix product is computed as (J^T J v / n) / damping rather than J^T J v / (n · damping), so results differ from the legacy path in the last bits; a test checks they agree to 1e-5.
- Wall times come from 4 parallel single-threaded processes on a shared CPU; the intervals on time-based metrics are wide.
- Novelty is measured with the repository's `residual_novelty` on the source hold-out rows; drift is held-out teacher MSE (not halved), so it is not on the same scale as the steering tolerance.
- Only 2 members, 10 steps, 2 small datasets and one MLP family. Larger models may have a wider spread in curvature scale, which is where relative damping would earn its cost.
- The accepted-steps-per-second metric rewards cheap, unconverged solves; novelty achieved per second is the more useful target and favours 25 to 50 CG steps.

## Files

- `raw_w64/`: full grid, width 64, both objectives, 12 CG steps, with independent ensembles (one JSON per dataset and seed).
- `raw_w256/`: width 256, residual objective.
- `raw_cg25/`, `raw_cg50/`, `raw_cg100/`: residual objective with larger CG budgets.
- `steps_example_breast-cancer_s0_cg50.json`: per-step diagnostics for one seed.
- `tables_*.md`: full tables generated by `solver_report.py`; `tables_cg_budget.md` is the paired CG-budget table.

Reproduce:

```
python -m hnc_repr.experiments.solver_bench --workers 4 --out results/e4_solver/raw_w64
python -m hnc_repr.experiments.solver_bench --workers 4 --widths 256 --objectives residual --no-independent --out results/e4_solver/raw_w256
python -m hnc_repr.experiments.solver_bench --workers 4 --cg-steps 100 --fixed 1e-4 1e-3 1e-2 --relative 1e-2 --objectives residual --no-independent --out results/e4_solver/raw_cg100
python -m hnc_repr.experiments.solver_bench --workers 4 --cg-steps 50 --fixed 1e-4 1e-3 --relative 1e-3 --objectives residual --no-independent --out results/e4_solver/raw_cg50
python -m hnc_repr.experiments.solver_report results/e4_solver/raw_w64 --out results/e4_solver/tables_w64.md
```
