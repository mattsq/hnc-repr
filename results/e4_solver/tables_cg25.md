
#### breast-cancer, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 0.89 | 7.38 | 2.50 | 2.77e-04 | 3.78e-04 | 1.5 | 0.928 |
| fixed=0.001 | 0.001 | 0.89 | 7.53 | 2.52 | 2.75e-04 | 3.72e-04 | 0.61 | 0.928 |
| relative=0.001 | 0.0027 | 0.94 | 7.55 | 2.64 | 2.78e-04 | 3.56e-04 | 0.3 | 0.928 |
| fixed=0.0001+jacobi | 0.0001 | 1.00 | 11.68 | 1.71 | 3.63e-04 | 4.06e-04 | 0.96 | 0.928 |
| fixed=0.001+jacobi | 0.001 | 0.90 | 7.44 | 2.51 | 2.95e-04 | 3.80e-04 | 0.63 | 0.928 |
| relative=0.001+jacobi | 0.0027 | 0.85 | 6.30 | 2.96 | 2.80e-04 | 3.51e-04 | 0.38 | 0.928 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | -0.146 ± 1.98 | 2.25e-06 ± 1.42e-05 | 6.57e-06 ± 5e-06 | -0.0127 ± 0.478 | 0 ± 0 |
| relative=0.001 | 0.0171 ± 3.98 | 3.33e-06 ± 3.09e-05 | -1.57e-05 ± 6.48e-06 | 0.123 ± 0.986 | 0 ± 0 |
| fixed=0.0001+jacobi | 4.15 ± 3.53 | 8.8e-05 ± 7.65e-05 | 3.37e-05 ± 5.94e-05 | -0.801 ± 0.721 | 0 ± 0 |
| fixed=0.001+jacobi | -0.0895 ± 5.61 | 1.98e-05 ± 2.47e-05 | 7.79e-06 ± 2.58e-05 | -0.00582 ± 1.15 | 0 ± 0 |
| relative=0.001+jacobi | -1.23 ± 6.43 | 4.9e-06 ± 3.22e-05 | -2.14e-05 ± 9.14e-06 | 0.447 ± 1.6 | 0 ± 0 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 2.50 | 1% | 0% | 0% | 25% | 14% | 41% | 57% |
| fixed=0.001 | 2.52 | 2% | 0% | 0% | 25% | 14% | 41% | 56% |
| relative=0.001 | 2.64 | 2% | 13% | 0% | 23% | 13% | 38% | 46% |
| fixed=0.0001+jacobi | 1.71 | 2% | 0% | 4% | 37% | 19% | 60% | 32% |
| fixed=0.001+jacobi | 2.51 | 2% | 0% | 5% | 25% | 13% | 41% | 51% |
| relative=0.001+jacobi | 2.96 | 1% | 12% | 3% | 21% | 11% | 34% | 49% |

#### synthetic, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 0.74 | 4.08 | 3.74 | 2.03e-04 | 9.35e-04 | 1.1 | 0.735 |
| fixed=0.001 | 0.001 | 0.76 | 4.43 | 3.55 | 1.98e-04 | 9.06e-04 | 0.49 | 0.736 |
| relative=0.001 | 0.0019 | 0.87 | 5.10 | 3.51 | 1.92e-04 | 8.75e-04 | 0.25 | 0.736 |
| fixed=0.0001+jacobi | 0.0001 | 0.96 | 8.27 | 2.35 | 2.17e-04 | 1.04e-03 | 0.96 | 0.737 |
| fixed=0.001+jacobi | 0.001 | 0.95 | 7.28 | 2.72 | 2.00e-04 | 9.11e-04 | 0.48 | 0.735 |
| relative=0.001+jacobi | 0.0019 | 0.83 | 5.07 | 3.65 | 1.92e-04 | 8.51e-04 | 0.31 | 0.736 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | -0.349 ± 2.59 | 4.93e-06 ± 2.63e-06 | 2.9e-05 ± 1.9e-05 | 0.186 ± 1.01 | -0.000333 ± 0.000925 |
| relative=0.001 | 0.668 ± 2.59 | -5.69e-06 ± 3.73e-06 | -3.1e-05 ± 2.05e-05 | -0.0443 ± 0.935 | 0.000333 ± 0.000925 |
| fixed=0.0001+jacobi | 3.84 ± 2.34 | 1.92e-05 ± 9.07e-06 | 0.000132 ± 5.75e-05 | -1.2 ± 0.734 | 0.001 ± 0.00185 |
| fixed=0.001+jacobi | 2.85 ± 1.78 | 2.07e-06 ± 6.46e-06 | 5.64e-06 ± 2.74e-05 | -0.83 ± 0.478 | -0.000333 ± 0.00173 |
| relative=0.001+jacobi | 0.643 ± 3.84 | -6.3e-06 ± 1.06e-05 | -5.45e-05 ± 6.76e-05 | 0.101 ± 1.65 | 2.22e-17 ± 0.00146 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 3.74 | 1% | 0% | 0% | 23% | 11% | 36% | 62% |
| fixed=0.001 | 3.55 | 1% | 0% | 0% | 22% | 12% | 35% | 63% |
| relative=0.001 | 3.51 | 1% | 12% | 0% | 21% | 12% | 35% | 51% |
| fixed=0.0001+jacobi | 2.35 | 2% | 0% | 4% | 33% | 18% | 54% | 38% |
| fixed=0.001+jacobi | 2.72 | 2% | 0% | 4% | 28% | 15% | 46% | 48% |
| relative=0.001+jacobi | 3.65 | 1% | 11% | 3% | 21% | 11% | 34% | 50% |
