# K1: Exact projection and representation-freedom audit

Round 3b brief K1 (`plans/round3b-briefs.md`). Solver additions: `hnc_repr/core.py`. Diagnostics: `hnc_repr/projection_audit.py`. Driver: `hnc_repr/experiments/projection_audit.py`; tables: `hnc_repr/experiments/projection_audit_report.py` → `tables.md`, `summary.json`; raw per-unit JSON in `small/` and `strong/`. Tests: `tests/test_projection_audit.py`.

## Question

1. Is the CG direction the soft null-space projection it is meant to be, and at what setting?
2. What is the effective constrained rank against parameter count and embedding size?
3. How much of a steering gradient survives the projection, and how much of what survives moves the probed representation in a way that is not just an affine reparametrisation?
4. Is affine equivalence (or head-rank collapse) the whole story at our default settings?
5. Which embedding size or preserved-output configuration admits real freedom (input to K3)?

## Short answer

__SHORT__

## Setup

### Solvers (`core.py`, additions only; defaults and existing tests unchanged)

- `gauss_newton_matrix(output, theta)`: dense G = JᵀJ/n by chunked vectorised VJPs; accepts a list of row-chunk callables, which makes assembly much cheaper. Practical up to about 2·10⁴ parameters (about 40 s for 7k parameters and 20k outputs on one core).
- `exact_soft_project(G, g, μ)`: (I + G/μ)⁻¹ g by Cholesky (or a supplied eigendecomposition), in float64.
- `output_kernel`, `woodbury_soft_project`: the exact solve in output space, g − Jᵀ(mμI + JJᵀ)⁻¹Jg, for a row subsample (m up to a few thousand outputs); J is never stored.
- `continuation_step(..., projection='exact' | 'woodbury', exact_outputs=...)`. Default `'cg'`.
- Cherry-picked from the stopped G2 branch (`claude/project-thread-qevkpc`, core.py only): `cg(..., history=True)`, `lanczos_spectrum`, `projected_curvature`, `continuation_step(cg_history=, curvature=)`, merged with `accept='drift'` from the base branch.
- Tests check the dense, Cholesky, eigendecomposition, Woodbury and CG solves against `torch.linalg.solve`, that exact and Woodbury steps stay in the null space, and (`test_null_space_changes_are_affine_on_constrained_rows`) the critique's affine-equivalence argument itself on a toy encoder: with full-column-rank linear heads, exact null directions change the embedding only affinely on the constrained rows.

### "Exact" walks

Each step of an "exact" walk solves the projection with CG run to a relative residual of 1e-5 (at most 1,000 iterations; 3,000 for the strong anchor). At every audit checkpoint this direction was compared with the dense Cholesky solve: cosine 1.0000, relative error ≤ 1.2e-5 (T2). Dense solves at every step would have cost 50 s per step instead of 1 s. Converged walks cost about 4 to 5 times a CG 50 walk (26 to 35 s against 7 s for 40 steps on the small anchor).

### Anchors, rows and walks

- **Small anchor** (the round 1/2 default: `tabular.pretrain`, width 64, embedding 16, linear reconstruction and mask heads, 300 steps) on synthetic and breast-cancer, seeds 0 to 4. Splits, steering rows (256 clean + 256 corrupted, fewer on breast-cancer: 114 + 114) and frozen corruption as in F3 (`strong_anchor.load_task`, seed + 42 generator). Held-out metrics use the source hold-out partition (synthetic 400 rows, breast-cancer 57), disjoint from steering; teacher MSE on clean + corrupted hold-out rows.
- **Strong anchor**: the F3 stage 2 recipe for large tables (`s10000_w256_unw_mlp`: width 256, MLP heads, up to 10,000 steps with early stopping), on synthetic, adult and abalone, **seeds 0 to 2 (scouting)**. 86k to 155k parameters. Exact solves by Woodbury on a steering-row subsample (2,560 to 2,960 outputs: 7 to 37 clean and corrupted row pairs), plus converged CG on the full steering set.
- **Walks**: residual steering against the anchor, damping μ = 1e-3, `accept='drift'` unless stated. Regime A: step 0.1, tolerance 1e-3 (the round 1/2 default, run to 40 steps; 20 for the strong anchor). Regime B: step 0.2, tolerance 1e-2 (E2's loose regime). Checkpoints at 10, 20, 40. Solvers: exact, CG 50, CG 12. Controls on the default small cell: `accept='objective'` (the old rule) and a random walk (objective None every step) with the exact solver.
- **Rank sweep**: embedding {16, 64} × preserved outputs {reconstruction + mask, reconstruction only, the first 4 reconstruction columns}. The anchor is always trained on reconstruction + mask; only the preserved function changes. Seeds 0 to 2 (scouting). Sweep cells measure affine, kernel and novelty on up to 600 non-steering rows (hold-out plus pretraining partition) so that affine fits with 65 regressors stay well determined.
- **Probes**: F3's `Prober` (E2 pool design, 10 stratified 50/50 resplits, tuned probe for classification, clipped `tuned_ridge` for regression), anchor against anchor + member. Gains are percentage points (R² × 100 for abalone), mean ± 95 % t-interval over seeds.

### Measures (`projection_audit.py`)

- **Affine R²**: OLS R² of the member embedding on [anchor embedding, 1]. **Kernel R²**: RBF kernel ridge of member on anchor, fitted on half the rows (gamma and alpha by 3-fold CV) and scored on the other half. **Novelty**: `residual_novelty` on held-out rows (1 − ridge R², so it tracks 1 − affine R²).
- **Non-affine fraction** of a change field δz(x): share of its energy not explained by an affine function of z₀(x) over the same rows.
- **Observability** (default small cell, dense eigendecomposition of G): near-null space = eigenvectors with eigenvalue below μ. For each, the change it induces in the embedding (held-out and steering rows) and in each hidden layer (48 held-out rows). "Invisible" = change below 1 % of the RMS change over all parameter directions.
- **Survival**: ‖Pg‖/‖g‖ for residual, logdet, CKA and random gradients, with the exact projection; also the non-affine fraction of the first-order embedding change J_z g and J_z Pg. The novelty objectives are stationary at the anchor (their gradient is zero there), so survival is measured along the exact walk at steps 10, 20 and 40; only the random direction is measured at the anchor.
- **Heads**: singular values of the stacked linear head [reconstruction; mask] (and of its preserved rows in the sweep); for MLP heads, the singular values of the decoder Jacobian ∂output/∂z averaged over 64 rows.

## Results

All tables are in `tables.md` (T1 to T8); the key rows are below.

__RESULTS__

## Verdict

__VERDICT__

## Caveats

- Breast-cancer has only 57 hold-out rows. Its held-out affine and kernel R² in the default cell rest on 57 rows (kernel R² is fitted on 28), so its kernel R² is unreliable; the sweep cells use up to 600 rows instead. No probe claim rests on breast-cancer alone.
- Kernel R² is a lower bound on how much of the member is a nonlinear function of the anchor (one RBF kernel, a small grid); "new information" is therefore at most 1 − kernel R², not exactly that.
- The strong anchor and the rank sweep are scouting runs (3 seeds). Strong-anchor exact solves are on a row subsample (Woodbury) or by converged CG; there is no dense solve for 10⁵ parameters.
- Hidden-layer non-affine fractions use 48 rows for 64-wide layers, so an affine map fits them exactly; the hidden-layer rows of T4 report visibility only.
- Probe gains here are a single member against the anchor, with no independent, wider or random-bank control beyond the random walk on the small anchor. They are diagnostics, not bank claims.
- Two pool workers were killed for lack of memory during the run (dense 13k × 13k matrices); the affected units were rerun from scratch, so no unit is partial.

## Notes for the README

__NOTES__
