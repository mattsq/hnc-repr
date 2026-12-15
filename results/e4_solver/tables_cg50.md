
#### breast-cancer, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 0.98 | 6.85 | 2.88 | 3.78e-04 | 6.02e-04 | 1.4 | 0.930 |
| fixed=0.001 | 0.001 | 0.96 | 6.37 | 3.05 | 2.89e-04 | 4.27e-04 | 0.22 | 0.928 |
| relative=0.001 | 0.0027 | 0.87 | 4.70 | 3.80 | 2.78e-04 | 3.67e-04 | 0.032 | 0.928 |
| fixed=0.0001+jacobi | 0.0001 | 1.00 | 7.91 | 2.53 | 4.13e-04 | 4.76e-04 | 0.8 | 0.928 |
| fixed=0.001+jacobi | 0.001 | 0.96 | 6.05 | 3.21 | 3.02e-04 | 4.00e-04 | 0.41 | 0.930 |
| relative=0.001+jacobi | 0.0027 | 0.86 | 4.53 | 4.01 | 2.81e-04 | 3.59e-04 | 0.15 | 0.928 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | 0.481 ± 0.967 | 8.84e-05 ± 2.05e-05 | 0.000175 ± 8.58e-05 | -0.166 ± 0.297 | 0.00233 ± 0.00646 |
| relative=0.001 | -1.67 ± 1.05 | -1.1e-05 ± 3.04e-05 | -6.03e-05 ± 3.98e-05 | 0.756 ± 0.403 | 0 ± 0 |
| fixed=0.0001+jacobi | 1.54 ± 1.54 | 0.000124 ± 5.67e-05 | 4.92e-05 ± 4.03e-05 | -0.512 ± 0.447 | 0 ± 0 |
| fixed=0.001+jacobi | -0.322 ± 1.96 | 1.25e-05 ± 2.2e-05 | -2.66e-05 ± 3.15e-05 | 0.167 ± 0.66 | 0.00233 ± 0.00646 |
| relative=0.001+jacobi | -1.84 ± 1.67 | -8.2e-06 ± 3.95e-05 | -6.78e-05 ± 3.39e-05 | 0.959 ± 0.836 | 0 ± 0 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 2.88 | 1% | 0% | 0% | 44% | 23% | 71% | 26% |
| fixed=0.001 | 3.05 | 1% | 0% | 0% | 40% | 21% | 65% | 33% |
| relative=0.001 | 3.80 | 1% | 9% | 0% | 32% | 17% | 51% | 38% |
| fixed=0.0001+jacobi | 2.53 | 1% | 0% | 3% | 48% | 25% | 79% | 16% |
| fixed=0.001+jacobi | 3.21 | 1% | 0% | 2% | 38% | 20% | 63% | 33% |
| relative=0.001+jacobi | 4.01 | 1% | 8% | 2% | 31% | 16% | 50% | 38% |

#### synthetic, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 0.95 | 5.58 | 3.42 | 2.48e-04 | 1.31e-03 | 0.79 | 0.737 |
| fixed=0.001 | 0.001 | 0.92 | 4.90 | 3.86 | 2.01e-04 | 9.51e-04 | 0.087 | 0.736 |
| relative=0.001 | 0.0019 | 1.00 | 5.04 | 3.97 | 1.93e-04 | 8.81e-04 | 0.021 | 0.737 |
| fixed=0.0001+jacobi | 0.0001 | 1.00 | 6.13 | 3.26 | 2.49e-04 | 1.18e-03 | 0.58 | 0.738 |
| fixed=0.001+jacobi | 0.001 | 0.96 | 5.13 | 3.77 | 2.00e-04 | 9.37e-04 | 0.19 | 0.737 |
| relative=0.001+jacobi | 0.0019 | 0.97 | 4.51 | 4.33 | 1.91e-04 | 8.74e-04 | 0.1 | 0.737 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | 0.681 ± 2.04 | 4.74e-05 ± 1.52e-05 | 0.000361 ± 0.000181 | -0.437 ± 0.922 | 0.001 ± 0.00403 |
| relative=0.001 | 0.142 ± 1.44 | -8.33e-06 ± 4.72e-06 | -6.99e-05 ± 3.23e-05 | 0.106 ± 0.638 | 0.000333 ± 0.000925 |
| fixed=0.0001+jacobi | 1.23 ± 1.47 | 4.83e-05 ± 1.28e-05 | 0.000226 ± 4.34e-05 | -0.599 ± 0.676 | 0.00133 ± 0.0037 |
| fixed=0.001+jacobi | 0.231 ± 1.28 | -4.44e-07 ± 3.65e-06 | -1.32e-05 ± 1.77e-05 | -0.09 ± 0.527 | 0.000667 ± 0.00185 |
| relative=0.001+jacobi | -0.394 ± 1.07 | -9.92e-06 ± 3.25e-06 | -7.7e-05 ± 2.4e-05 | 0.472 ± 0.412 | 0.000667 ± 0.00185 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 3.42 | 1% | 0% | 0% | 45% | 22% | 70% | 28% |
| fixed=0.001 | 3.86 | 1% | 0% | 0% | 38% | 21% | 62% | 36% |
| relative=0.001 | 3.97 | 1% | 10% | 0% | 37% | 19% | 59% | 29% |
| fixed=0.0001+jacobi | 3.26 | 1% | 0% | 3% | 46% | 24% | 76% | 19% |
| fixed=0.001+jacobi | 3.77 | 1% | 0% | 3% | 39% | 21% | 63% | 32% |
| relative=0.001+jacobi | 4.33 | 1% | 9% | 2% | 34% | 18% | 56% | 31% |
