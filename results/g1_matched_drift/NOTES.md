# G1 (matched-drift controls): stopped before any run

Stopped on 2026-12-15 at Matt's request (round 3 is being redesigned). No experiment was run and there are no results.

## What is on this branch (untested, no unit tests yet)

- `hnc_repr/controls.py`: added `random_bank(...)` (soft-null-space random walk via `core.continuation_step` with `objective=None`, optional snapshots and stop-at-target-drift) and `noisy_copies(anchor_embeddings, scale, n, seed)` (Gaussian embedding noise rescaled so `||E|| / ||Z|| == scale` exactly). Existing behaviour unchanged.
- `hnc_repr/novelty.py`: added `relative_difference(member, anchor)`.
- `hnc_repr/experiments/matched_drift.py`: full G1 driver and analysis (drift-indexed fronts, matched-level interpolation, pooled stats). It compiles but has never been run.

## Design choices made so far

- Synthetic and breast-cancer use the F2 small anchor (where the random bank's +4 points was found); adult, california-housing and digits use F3's selected strong recipe.
- "Unprojected" steps reuse `continuation_step` with `damping=1e12`, which turns the projection into the identity (CG returns the raw gradient in one iteration) while keeping restoration, tolerance and backtracking identical.
- Step counts 10/20/40 are snapshots of one 40-step walk per member (exact for random; approximate for steered methods).
- Budget pruning planned for strong-anchor tables: cka dropped, step sizes {0.1, 0.2}, tolerance 1e-3 only.

## Timing measured (seed 0, one core per job)

| table | strong-anchor pretrain | 3 continuation steps, CG 50 | CG relative residual | probe score (10 resplits x 2 budgets) |
|---|---|---|---|---|
| adult | 46 s | 2.8 s | 0.02 | 3.8 s |
| california-housing | 31 s | 1.5 s | 1.60 (unsolved, as in F3) | 0.1 s |
| digits | 25 s | 2.2 s | 0.08 | 3.9 s |

The tuned probe returned identical scores for the anchor and the anchor repeated three times on all three tables, confirming duplication invariance.
