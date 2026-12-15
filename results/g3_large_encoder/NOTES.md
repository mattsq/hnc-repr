# G3 (larger encoder, matched compute): stopped early

Stopped on request on 2026-12-15 before stage 2, because round 3 is being redesigned. No PR.

## What was done
- `hnc_repr/pretraining.py`: backward-compatible additions only. `ENCODER_SIZES` presets
  (base 256/2/16, medium 512/3/32, large 1024/4/32) and `PretrainConfig.max_seconds`
  (wall-clock budget, default 0 = no limit, so F3 recipes are unchanged). Not yet covered by new tests.
- A one-seed timing scout on adult (seed 0, one CPU thread, MLP heads). Per-step pretraining time
  was measured over 300 steps and extrapolated to F3's 10k-step cap; HNC member = 20 residual
  steps, step 0.1, tolerance 1e-3, CG 50.

| encoder | parameters | pretrain step | 10k-step run | HNC member | member / 10k run | CG relative residual |
|---|---|---|---|---|---|---|
| 256/2/16 | 155k | 21 ms* | ~211 s* | 15 s | 0.07* | 1e-4 to 1e-3 |
| 512/3/32 | 728k | 12 ms | ~121 s | 59 s | 0.49 | 1e-4 to 8e-4 |
| 1024/4/32 | 3.55M | 48 ms | ~478 s | 294 s | 0.62 | 2e-4 to 2e-3 |

*The first (base) row includes warm-up overhead; F3 measured 0.39 for this size on adult.

## Finding so far (one table, one seed, extrapolated)
- The brief's hypothesis that an HNC member costs under 0.2 of an independent run at about 10x
  parameters does not hold on adult: the ratio rises from about 0.4 (F3 size) to 0.5 to 0.6.
  Both costs scale linearly with parameters once compute-bound, so the ratio is set by
  (20 steps x 50 CG x JVP+VJP on 512 rows) versus (pretraining steps x batch 128), not by model size.
  HNC only gets cheap relative to pretraining if pretraining runs many more steps or the
  steering set shrinks.
- CG 50 converged on adult at all three sizes (relative residual under 0.002).
- Feasibility: a full stage 2 (budgets 2, 4, 8, all controls) costs about 57 anchor runs per
  table and seed; at the 1024 size that is far beyond 3 hours on 4 cores. Budgets 2 and 4 at
  the 512 size on 3 to 4 tables was the planned pruned design.

Scout script was not committed (throwaway); numbers above are from its output.
