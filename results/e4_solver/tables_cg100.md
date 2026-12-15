
#### breast-cancer, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 1.00 | 4.81 | 4.16 | 2.91e-04 | 6.03e-04 | 0.9 | 0.930 |
| fixed=0.001 | 0.001 | 1.00 | 4.50 | 4.46 | 2.86e-04 | 4.41e-04 | 0.012 | 0.928 |
| fixed=0.01 | 0.01 | 0.71 | 3.11 | 4.87 | 2.59e-04 | 3.03e-04 | 8.5e-06 | 0.928 |
| relative=0.01 | 0.027 | 0.68 | 3.29 | 4.47 | 2.39e-04 | 2.75e-04 | 8e-06 | 0.928 |
| fixed=0.0001+jacobi | 0.0001 | 1.00 | 4.56 | 4.38 | 4.31e-04 | 5.61e-04 | 0.75 | 0.930 |
| fixed=0.001+jacobi | 0.001 | 0.99 | 4.03 | 4.93 | 2.86e-04 | 4.31e-04 | 0.15 | 0.928 |
| fixed=0.01+jacobi | 0.01 | 0.71 | 2.57 | 5.96 | 2.59e-04 | 3.03e-04 | 0.00061 | 0.928 |
| relative=0.01+jacobi | 0.027 | 0.68 | 2.69 | 5.57 | 2.39e-04 | 2.75e-04 | 8.9e-06 | 0.928 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | 0.318 ± 0.499 | 4.48e-06 ± 7.24e-05 | 0.000163 ± 0.000103 | -0.293 ± 0.456 | 0.00233 ± 0.00646 |
| fixed=0.01 | -1.38 ± 2.07 | -2.73e-05 ± 3.44e-05 | -0.000137 ± 3.7e-05 | 0.418 ± 1.02 | 0 ± 0 |
| relative=0.01 | -1.21 ± 2.31 | -4.72e-05 ± 1.29e-05 | -0.000165 ± 4.17e-05 | 0.0104 ± 1.11 | 0 ± 0 |
| fixed=0.0001+jacobi | 0.0691 ± 0.243 | 0.000144 ± 0.000161 | 0.00012 ± 5.65e-05 | -0.0748 ± 0.247 | 0.00233 ± 0.00646 |
| fixed=0.001+jacobi | -0.469 ± 0.427 | -7.97e-07 ± 5.42e-06 | -9.36e-06 ± 1.12e-05 | 0.469 ± 0.38 | 0 ± 0 |
| fixed=0.01+jacobi | -1.92 ± 1.83 | -2.73e-05 ± 3.46e-05 | -0.000137 ± 3.69e-05 | 1.51 ± 1.38 | 0 ± 0 |
| relative=0.01+jacobi | -1.81 ± 2.05 | -4.72e-05 ± 1.29e-05 | -0.000165 ± 4.17e-05 | 1.11 ± 1.61 | 0 ± 0 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 4.16 | 1% | 0% | 0% | 57% | 28% | 91% | 7% |
| fixed=0.001 | 4.46 | 1% | 0% | 0% | 50% | 26% | 82% | 17% |
| fixed=0.01 | 4.87 | 1% | 0% | 0% | 34% | 18% | 56% | 43% |
| relative=0.01 | 4.47 | 1% | 8% | 0% | 24% | 13% | 39% | 52% |
| fixed=0.0001+jacobi | 4.38 | 1% | 0% | 2% | 53% | 28% | 89% | 8% |
| fixed=0.001+jacobi | 4.93 | 1% | 0% | 1% | 48% | 25% | 80% | 18% |
| fixed=0.01+jacobi | 5.96 | 1% | 0% | 1% | 38% | 20% | 64% | 34% |
| relative=0.01+jacobi | 5.57 | 1% | 6% | 1% | 32% | 17% | 53% | 39% |

#### synthetic, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 1.00 | 3.92 | 5.10 | 2.39e-04 | 1.45e-03 | 0.35 | 0.738 |
| fixed=0.001 | 0.001 | 0.97 | 3.45 | 5.67 | 2.01e-04 | 9.59e-04 | 0.0029 | 0.736 |
| fixed=0.01 | 0.01 | 0.52 | 1.84 | 5.95 | 1.77e-04 | 7.17e-04 | 8e-06 | 0.737 |
| relative=0.01 | 0.019 | 0.55 | 2.01 | 5.52 | 1.76e-04 | 6.85e-04 | 7.2e-06 | 0.736 |
| fixed=0.0001+jacobi | 0.0001 | 1.00 | 4.01 | 4.99 | 2.58e-04 | 1.37e-03 | 0.38 | 0.739 |
| fixed=0.001+jacobi | 0.001 | 1.00 | 3.59 | 5.57 | 2.00e-04 | 9.54e-04 | 0.055 | 0.737 |
| fixed=0.01+jacobi | 0.01 | 0.52 | 1.39 | 7.69 | 1.77e-04 | 7.17e-04 | 3.6e-05 | 0.737 |
| relative=0.01+jacobi | 0.019 | 0.55 | 1.59 | 6.97 | 1.76e-04 | 6.85e-04 | 8.8e-06 | 0.736 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | 0.47 ± 0.604 | 3.74e-05 ± 3.36e-05 | 0.000495 ± 5.23e-05 | -0.568 ± 0.656 | 0.00133 ± 0.00449 |
| fixed=0.01 | -1.61 ± 1.29 | -2.4e-05 ± 6.06e-06 | -0.000242 ± 6.31e-05 | 0.283 ± 1.15 | 0.000333 ± 0.00173 |
| relative=0.01 | -1.44 ± 0.672 | -2.55e-05 ± 8.18e-06 | -0.000275 ± 9.29e-05 | -0.148 ± 0.695 | -0.000333 ± 0.00173 |
| fixed=0.0001+jacobi | 0.557 ± 0.65 | 5.67e-05 ± 1.56e-05 | 0.000408 ± 0.000118 | -0.683 ± 0.674 | 0.00233 ± 0.00519 |
| fixed=0.001+jacobi | 0.137 ± 0.635 | -7.74e-07 ± 1.69e-06 | -4.62e-06 ± 1.06e-05 | -0.0985 ± 0.685 | 0.000333 ± 0.000925 |
| fixed=0.01+jacobi | -2.06 ± 0.974 | -2.4e-05 ± 6.06e-06 | -0.000242 ± 6.31e-05 | 2.01 ± 1.1 | 0.000333 ± 0.00173 |
| relative=0.01+jacobi | -1.86 ± 0.572 | -2.55e-05 ± 8.18e-06 | -0.000274 ± 9.29e-05 | 1.3 ± 0.564 | -0.000333 ± 0.00173 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 5.10 | 1% | 0% | 0% | 57% | 28% | 90% | 9% |
| fixed=0.001 | 5.67 | 1% | 0% | 0% | 49% | 26% | 79% | 20% |
| fixed=0.01 | 5.95 | 1% | 0% | 0% | 28% | 15% | 45% | 53% |
| relative=0.01 | 5.52 | 1% | 7% | 0% | 21% | 11% | 34% | 57% |
| fixed=0.0001+jacobi | 4.99 | 1% | 0% | 2% | 53% | 28% | 87% | 9% |
| fixed=0.001+jacobi | 5.57 | 1% | 0% | 1% | 48% | 26% | 79% | 18% |
| fixed=0.01+jacobi | 7.69 | 0% | 0% | 1% | 35% | 19% | 58% | 40% |
| relative=0.01+jacobi | 6.97 | 1% | 5% | 1% | 29% | 15% | 47% | 46% |
