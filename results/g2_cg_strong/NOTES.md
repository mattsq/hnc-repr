# G2 (stopped early): CG convergence on the strong anchor

Stopped on request before the diagnosis sweep and the stage 2 rerun. No PR.

## What is on this branch

- `hnc_repr/core.py` (backward-compatible additions; defaults unchanged, `tests/test_core*.py` pass):
  `cg(..., history=True)` records the relative residual after each iteration;
  `lanczos_spectrum` (Ritz values of G = J.T J / n); `projected_curvature`;
  `continuation_step(..., cg_history=True, curvature=True)`.
- `hnc_repr/experiments/cg_strong.py`: untested draft driver (diagnose, select, stage2, analyze). No tests yet.

## Partial finding (abalone, seed 0 only, F3 stage 2 anchor and steering rows)

- Top Gauss–Newton eigenvalue about 17.7 (Lanczos, 80 steps); mean eigenvalue about 2.8
  (trace estimate 2.4e5 over 86,564 parameters). With fixed damping 1e-3 the damped system
  has condition number about 1.8e4.
- CG does not diverge; its residual first rises (about 10 at iteration 10) and then falls slowly:
  about 1.1 at 50 steps, 0.3 at 100, 0.03 at 200 (random right-hand side).
- Float64 gives the same path, so this is conditioning, not float32 round-off.
- Larger damping converges fast: damping 1e-2 reaches 0.03 at 50 steps, 1e-1 reaches 0.004 at 25.
  Relative damping 1e-3 of the top eigenvalue (about 0.018) should therefore converge in 50 steps,
  but it changes the projection (weaker null-space filter), unlike fixed 1e-3 with CG 200.
- Not yet checked: the other tables and seeds, Jacobi preconditioning, and whether F3's verdict changes.
