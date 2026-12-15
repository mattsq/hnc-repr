
#### breast-cancer, objective random (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 1.00 | 23.98 | 0.84 | 4.02e-05 | 6.95e-05 | 8 | 0.928 |
| fixed=0.001 | 0.001 | 1.00 | 24.40 | 0.83 | 4.07e-05 | 6.96e-05 | 2.4 | 0.928 |
| fixed=0.01 | 0.01 | 1.00 | 23.79 | 0.85 | 4.59e-05 | 7.03e-05 | 0.2 | 0.928 |
| relative=0.001 | 0.0027 | 1.00 | 17.07 | 1.18 | 4.18e-05 | 6.97e-05 | 0.92 | 0.928 |
| relative=0.01 | 0.027 | 1.00 | 16.98 | 1.19 | 5.36e-05 | 7.11e-05 | 0.034 | 0.928 |
| relative=0.1 | 0.27 | 1.00 | 16.87 | 1.20 | 7.99e-05 | 7.25e-05 | 2e-05 | 0.928 |
| fixed=0.0001+jacobi | 0.0001 | 1.00 | 22.68 | 0.89 | 1.11e-05 | 6.14e-05 | 5.4 | 0.928 |
| fixed=0.001+jacobi | 0.001 | 1.00 | 21.99 | 0.92 | 2.05e-05 | 6.47e-05 | 1.7 | 0.928 |
| fixed=0.01+jacobi | 0.01 | 1.00 | 21.01 | 0.96 | 3.56e-05 | 6.83e-05 | 0.43 | 0.928 |
| relative=0.001+jacobi | 0.0027 | 1.00 | 16.12 | 1.26 | 2.52e-05 | 6.61e-05 | 1 | 0.928 |
| relative=0.01+jacobi | 0.027 | 1.00 | 16.16 | 1.26 | 4.99e-05 | 7.03e-05 | 0.12 | 0.928 |
| relative=0.1+jacobi | 0.27 | 1.00 | 16.29 | 1.24 | 7.99e-05 | 7.25e-05 | 0.00015 | 0.928 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | -0.422 ± 2.33 | -5.45e-07 ± 4.08e-07 | -1.02e-07 ± 6.08e-08 | 0.0131 ± 0.0816 | 0 ± 0 |
| fixed=0.01 | -0.618 ± 1.35 | 5.16e-06 ± 2.46e-06 | 7.16e-07 ± 1.71e-07 | 0.0212 ± 0.0506 | 0 ± 0 |
| relative=0.001 | -7.33 ± 2.1 | 1.1e-06 ± 1.21e-06 | 1.51e-07 ± 5.29e-08 | 0.351 ± 0.0804 | 0 ± 0 |
| relative=0.01 | -7.42 ± 2.73 | 1.29e-05 ± 8.24e-06 | 1.48e-06 ± 1.64e-07 | 0.362 ± 0.144 | 0 ± 0 |
| relative=0.1 | -7.54 ± 1.97 | 3.92e-05 ± 2.58e-05 | 2.93e-06 ± 3.46e-07 | 0.374 ± 0.129 | 0 ± 0 |
| fixed=0.0001+jacobi | -1.72 ± 1.14 | -2.96e-05 ± 1.11e-05 | -8.23e-06 ± 1.78e-06 | 0.0608 ± 0.0381 | 0 ± 0 |
| fixed=0.001+jacobi | -2.41 ± 1.37 | -2.02e-05 ± 8.07e-06 | -4.89e-06 ± 1.02e-06 | 0.0955 ± 0.074 | 0 ± 0 |
| fixed=0.01+jacobi | -3.4 ± 1.91 | -5.1e-06 ± 4.28e-06 | -1.33e-06 ± 5.9e-07 | 0.138 ± 0.0906 | 0 ± 0 |
| relative=0.001+jacobi | -8.29 ± 0.658 | -1.55e-05 ± 6.06e-06 | -3.53e-06 ± 7.04e-07 | 0.431 ± 0.101 | 0 ± 0 |
| relative=0.01+jacobi | -8.25 ± 1.54 | 9.15e-06 ± 6.85e-06 | 7.59e-07 ± 2.62e-07 | 0.432 ± 0.145 | 0 ± 0 |
| relative=0.1+jacobi | -8.11 ± 2.03 | 3.92e-05 ± 2.58e-05 | 2.93e-06 ± 3.39e-07 | 0.417 ± 0.143 | 0 ± 0 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.84 | 0% | 0% | 0% | 35% | 21% | 59% | 39% |
| fixed=0.001 | 0.83 | 0% | 0% | 0% | 36% | 19% | 58% | 40% |
| fixed=0.01 | 0.85 | 0% | 0% | 0% | 36% | 20% | 59% | 39% |
| relative=0.001 | 1.18 | 0% | 29% | 0% | 26% | 14% | 41% | 28% |
| relative=0.01 | 1.19 | 0% | 29% | 0% | 26% | 14% | 41% | 29% |
| relative=0.1 | 1.20 | 0% | 29% | 0% | 26% | 14% | 41% | 28% |
| fixed=0.0001+jacobi | 0.89 | 0% | 0% | 8% | 33% | 18% | 54% | 36% |
| fixed=0.001+jacobi | 0.92 | 0% | 0% | 8% | 33% | 18% | 54% | 36% |
| fixed=0.01+jacobi | 0.96 | 0% | 0% | 8% | 32% | 20% | 54% | 36% |
| relative=0.001+jacobi | 1.26 | 0% | 27% | 6% | 24% | 13% | 40% | 26% |
| relative=0.01+jacobi | 1.26 | 0% | 27% | 6% | 24% | 13% | 39% | 26% |
| relative=0.1+jacobi | 1.24 | 0% | 27% | 6% | 24% | 14% | 40% | 26% |

#### breast-cancer, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 0.87 | 8.67 | 2.34 | 2.74e-04 | 3.14e-04 | 1.3 | 0.928 |
| fixed=0.001 | 0.001 | 0.88 | 9.68 | 2.15 | 2.74e-04 | 3.12e-04 | 1.1 | 0.928 |
| fixed=0.01 | 0.01 | 0.74 | 6.87 | 2.60 | 2.58e-04 | 2.89e-04 | 0.28 | 0.928 |
| relative=0.001 | 0.0027 | 0.88 | 8.14 | 2.39 | 2.73e-04 | 3.07e-04 | 0.74 | 0.928 |
| relative=0.01 | 0.027 | 0.74 | 5.82 | 2.92 | 2.45e-04 | 2.78e-04 | 0.063 | 0.928 |
| relative=0.1 | 0.27 | 0.83 | 7.36 | 2.59 | 2.21e-04 | 2.58e-04 | 5.7e-05 | 0.928 |
| fixed=0.0001+jacobi | 0.0001 | 0.87 | 9.62 | 1.85 | 3.05e-04 | 3.62e-04 | 1.4 | 0.928 |
| fixed=0.001+jacobi | 0.001 | 0.81 | 7.40 | 2.37 | 2.76e-04 | 3.38e-04 | 0.92 | 0.928 |
| fixed=0.01+jacobi | 0.01 | 0.78 | 6.87 | 2.62 | 2.65e-04 | 3.05e-04 | 0.3 | 0.928 |
| relative=0.001+jacobi | 0.0027 | 0.88 | 7.57 | 2.47 | 2.81e-04 | 3.27e-04 | 0.66 | 0.928 |
| relative=0.01+jacobi | 0.027 | 0.74 | 5.62 | 3.10 | 2.43e-04 | 2.81e-04 | 0.11 | 0.928 |
| relative=0.1+jacobi | 0.27 | 0.83 | 6.82 | 2.76 | 2.21e-04 | 2.58e-04 | 0.00017 | 0.928 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | -1 ± 3.67 | 7.63e-07 ± 2.99e-06 | 1.71e-06 ± 2.83e-06 | 0.192 ± 0.591 | 0 ± 0 |
| fixed=0.01 | -2.81 ± 6.91 | -1.51e-05 ± 2.22e-05 | -2.29e-05 ± 1.53e-05 | 0.453 ± 1.1 | 0 ± 0 |
| relative=0.001 | -1.54 ± 5.02 | -1.92e-07 ± 6.53e-06 | -4.49e-06 ± 6.4e-06 | 0.246 ± 0.799 | 0 ± 0 |
| relative=0.01 | -3.86 ± 6.1 | -2.87e-05 ± 6.21e-05 | -3.42e-05 ± 2.05e-05 | 0.77 ± 1.15 | 0 ± 0 |
| relative=0.1 | -2.32 ± 8.02 | -5.24e-05 ± 9.78e-05 | -5.37e-05 ± 1.83e-05 | 0.437 ± 1.88 | 0 ± 0 |
| fixed=0.0001+jacobi | -0.0616 ± 4.89 | 3.16e-05 ± 2.61e-05 | 4.96e-05 ± 5.43e-05 | -0.301 ± 1.2 | 0 ± 0 |
| fixed=0.001+jacobi | -2.27 ± 3.68 | 2.35e-06 ± 3.51e-05 | 2.64e-05 ± 4.22e-05 | 0.22 ± 0.627 | 0 ± 0 |
| fixed=0.01+jacobi | -2.81 ± 6.47 | -8.22e-06 ± 2.11e-05 | -6.49e-06 ± 2.39e-05 | 0.469 ± 1.27 | 0 ± 0 |
| relative=0.001+jacobi | -2.11 ± 4.62 | 7.31e-06 ± 2.21e-05 | 1.56e-05 ± 2.8e-05 | 0.322 ± 0.898 | 0 ± 0 |
| relative=0.01+jacobi | -4.06 ± 6.74 | -3.07e-05 ± 5.44e-05 | -3.06e-05 ± 2.06e-05 | 0.955 ± 1.62 | 0 ± 0 |
| relative=0.1+jacobi | -2.86 ± 7.6 | -5.24e-05 ± 9.77e-05 | -5.37e-05 ± 1.83e-05 | 0.608 ± 1.87 | 0 ± 0 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 2.34 | 2% | 0% | 0% | 15% | 8% | 25% | 72% |
| fixed=0.001 | 2.15 | 2% | 0% | 0% | 15% | 8% | 25% | 72% |
| fixed=0.01 | 2.60 | 2% | 0% | 0% | 12% | 7% | 20% | 77% |
| relative=0.001 | 2.39 | 2% | 14% | 0% | 12% | 7% | 20% | 63% |
| relative=0.01 | 2.92 | 1% | 11% | 0% | 10% | 6% | 16% | 70% |
| relative=0.1 | 2.59 | 2% | 14% | 0% | 12% | 7% | 20% | 64% |
| fixed=0.0001+jacobi | 1.85 | 2% | 0% | 4% | 16% | 9% | 26% | 66% |
| fixed=0.001+jacobi | 2.37 | 2% | 0% | 3% | 13% | 7% | 22% | 72% |
| fixed=0.01+jacobi | 2.62 | 2% | 0% | 3% | 12% | 7% | 20% | 74% |
| relative=0.001+jacobi | 2.47 | 2% | 13% | 3% | 12% | 7% | 20% | 61% |
| relative=0.01+jacobi | 3.10 | 1% | 12% | 2% | 10% | 6% | 17% | 67% |
| relative=0.1+jacobi | 2.76 | 2% | 13% | 3% | 11% | 6% | 19% | 63% |

#### synthetic, objective random (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 1.00 | 20.26 | 0.99 | 3.46e-05 | 9.40e-05 | 6.6 | 0.736 |
| fixed=0.001 | 0.001 | 1.00 | 20.44 | 0.99 | 3.52e-05 | 9.49e-05 | 2.2 | 0.736 |
| fixed=0.01 | 0.01 | 1.00 | 20.28 | 1.00 | 4.17e-05 | 1.01e-04 | 0.16 | 0.735 |
| relative=0.001 | 0.0019 | 1.00 | 13.67 | 1.46 | 3.59e-05 | 9.57e-05 | 1.3 | 0.736 |
| relative=0.01 | 0.019 | 1.00 | 13.72 | 1.46 | 4.73e-05 | 1.05e-04 | 0.058 | 0.735 |
| relative=0.1 | 0.19 | 1.00 | 13.54 | 1.49 | 7.31e-05 | 1.15e-04 | 4.2e-05 | 0.736 |
| fixed=0.0001+jacobi | 0.0001 | 1.00 | 18.07 | 1.12 | 9.95e-06 | 3.45e-05 | 5.3 | 0.735 |
| fixed=0.001+jacobi | 0.001 | 1.00 | 18.29 | 1.10 | 1.64e-05 | 5.43e-05 | 1.6 | 0.735 |
| fixed=0.01+jacobi | 0.01 | 1.00 | 18.85 | 1.06 | 3.34e-05 | 8.99e-05 | 0.3 | 0.736 |
| relative=0.001+jacobi | 0.0019 | 1.00 | 13.39 | 1.50 | 1.99e-05 | 6.41e-05 | 1.1 | 0.735 |
| relative=0.01+jacobi | 0.019 | 1.00 | 13.23 | 1.52 | 4.29e-05 | 9.97e-05 | 0.13 | 0.735 |
| relative=0.1+jacobi | 0.19 | 1.00 | 12.48 | 1.62 | 7.31e-05 | 1.15e-04 | 0.0002 | 0.736 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | -0.176 ± 1.64 | -5.72e-07 ± 1.68e-07 | -8.95e-07 ± 2.2e-07 | 0.00221 ± 0.0913 | 0 ± 0 |
| fixed=0.01 | -0.156 ± 2.72 | 6.45e-06 ± 1.16e-06 | 6.47e-06 ± 1.35e-06 | 0.0082 ± 0.136 | -0.000333 ± 0.000925 |
| relative=0.001 | -6.76 ± 3.14 | 6.74e-07 ± 4.04e-07 | 8.26e-07 ± 2.59e-07 | 0.474 ± 0.175 | 0 ± 0 |
| relative=0.01 | -6.72 ± 2.67 | 1.21e-05 ± 1.92e-06 | 1.03e-05 ± 1.71e-06 | 0.47 ± 0.131 | -0.000333 ± 0.000925 |
| relative=0.1 | -6.9 ± 4.01 | 3.79e-05 ± 1.82e-06 | 2.01e-05 ± 2.79e-06 | 0.498 ± 0.284 | 0 ± 0.00146 |
| fixed=0.0001+jacobi | -2.37 ± 4.42 | -2.53e-05 ± 1.28e-06 | -6.04e-05 ± 7.92e-06 | 0.126 ± 0.236 | -0.001 ± 0.00113 |
| fixed=0.001+jacobi | -2.14 ± 3.76 | -1.88e-05 ± 1.29e-06 | -4.06e-05 ± 4.06e-06 | 0.109 ± 0.209 | -0.000667 ± 0.00113 |
| fixed=0.01+jacobi | -1.59 ± 3.85 | -1.79e-06 ± 1.75e-06 | -4.93e-06 ± 1.79e-06 | 0.0731 ± 0.202 | 0 ± 0 |
| relative=0.001+jacobi | -7.05 ± 4.17 | -1.53e-05 ± 1.18e-06 | -3.08e-05 ± 3.76e-06 | 0.514 ± 0.298 | -0.000667 ± 0.00113 |
| relative=0.01+jacobi | -7.21 ± 3.93 | 7.66e-06 ± 2.83e-06 | 4.79e-06 ± 2.77e-06 | 0.526 ± 0.257 | -0.000333 ± 0.000925 |
| relative=0.1+jacobi | -7.96 ± 4.45 | 3.79e-05 ± 1.8e-06 | 2.01e-05 ± 2.79e-06 | 0.63 ± 0.337 | 0 ± 0.00146 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.99 | 0% | 0% | 0% | 37% | 21% | 60% | 38% |
| fixed=0.001 | 0.99 | 0% | 0% | 0% | 37% | 21% | 59% | 38% |
| fixed=0.01 | 1.00 | 0% | 0% | 0% | 37% | 21% | 59% | 38% |
| relative=0.001 | 1.46 | 0% | 29% | 0% | 26% | 14% | 42% | 28% |
| relative=0.01 | 1.46 | 0% | 30% | 0% | 25% | 15% | 42% | 27% |
| relative=0.1 | 1.49 | 0% | 29% | 0% | 26% | 15% | 43% | 26% |
| fixed=0.0001+jacobi | 1.12 | 0% | 0% | 9% | 33% | 18% | 54% | 35% |
| fixed=0.001+jacobi | 1.10 | 0% | 0% | 9% | 34% | 18% | 54% | 34% |
| fixed=0.01+jacobi | 1.06 | 0% | 0% | 9% | 33% | 20% | 55% | 34% |
| relative=0.001+jacobi | 1.50 | 0% | 28% | 6% | 24% | 13% | 39% | 25% |
| relative=0.01+jacobi | 1.52 | 0% | 27% | 6% | 25% | 13% | 40% | 25% |
| relative=0.1+jacobi | 1.62 | 0% | 25% | 6% | 28% | 13% | 42% | 25% |

#### synthetic, objective residual (means over 5 seeds)

| setting | damping used | accept rate | accepted/s | solver s | held-out drift | held-out novelty | CG rel. resid (median) | probe acc |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 0.0001 | 0.95 | 8.77 | 2.33 | 1.82e-04 | 7.57e-04 | 1.3 | 0.737 |
| fixed=0.001 | 0.001 | 0.89 | 7.75 | 2.54 | 1.81e-04 | 7.52e-04 | 0.96 | 0.736 |
| fixed=0.01 | 0.01 | 0.52 | 2.72 | 4.09 | 1.77e-04 | 6.98e-04 | 0.17 | 0.737 |
| relative=0.001 | 0.0019 | 0.88 | 6.52 | 3.06 | 1.80e-04 | 7.45e-04 | 0.7 | 0.736 |
| relative=0.01 | 0.019 | 0.52 | 2.29 | 4.68 | 1.74e-04 | 6.71e-04 | 0.064 | 0.736 |
| relative=0.1 | 0.19 | 0.71 | 4.06 | 3.67 | 1.72e-04 | 6.26e-04 | 5.5e-05 | 0.735 |
| fixed=0.0001+jacobi | 0.0001 | 0.78 | 6.47 | 2.77 | 1.95e-04 | 8.85e-04 | 1.2 | 0.736 |
| fixed=0.001+jacobi | 0.001 | 0.96 | 9.33 | 2.08 | 1.92e-04 | 8.44e-04 | 0.8 | 0.737 |
| fixed=0.01+jacobi | 0.01 | 0.66 | 4.28 | 3.56 | 1.79e-04 | 7.36e-04 | 0.19 | 0.736 |
| relative=0.001+jacobi | 0.0019 | 0.90 | 6.67 | 2.79 | 1.92e-04 | 8.32e-04 | 0.61 | 0.737 |
| relative=0.01+jacobi | 0.019 | 0.57 | 2.66 | 4.46 | 1.75e-04 | 6.92e-04 | 0.087 | 0.736 |
| relative=0.1+jacobi | 0.19 | 0.71 | 3.67 | 3.98 | 1.72e-04 | 6.26e-04 | 0.0002 | 0.735 |

Paired difference against `fixed=0.001` (setting minus baseline, mean ± 95% t half-width across seeds):

| setting | accepted_per_second | heldout_teacher_mse | heldout_novelty | solver_time | ensemble_accuracy |
|---|---|---|---|---|---|
| fixed=0.0001 | 1.02 ± 2.86 | 4.84e-07 ± 3.92e-06 | 5.15e-06 ± 4.68e-06 | -0.204 ± 0.66 | 0.000333 ± 0.000925 |
| fixed=0.01 | -5.03 ± 4.74 | -4.25e-06 ± 3.18e-06 | -5.4e-05 ± 2.24e-05 | 1.55 ± 1.54 | 0.000667 ± 0.00185 |
| relative=0.001 | -1.24 ± 3.67 | -9.77e-07 ± 2.64e-06 | -6.81e-06 ± 1.24e-05 | 0.524 ± 1.1 | 0 ± 0 |
| relative=0.01 | -5.46 ± 4.49 | -7.32e-06 ± 5.64e-06 | -8.09e-05 ± 3.61e-05 | 2.14 ± 1.45 | -0.000333 ± 0.00173 |
| relative=0.1 | -3.69 ± 5.64 | -9.52e-06 ± 7.22e-06 | -0.000126 ± 5.54e-05 | 1.13 ± 1.54 | -0.001 ± 0.00236 |
| fixed=0.0001+jacobi | -1.28 ± 3.14 | 1.41e-05 ± 8.39e-06 | 0.000134 ± 1.98e-05 | 0.231 ± 0.753 | -2.22e-17 ± 0.00327 |
| fixed=0.001+jacobi | 1.58 ± 4.29 | 1.1e-05 ± 8.36e-06 | 9.28e-05 ± 4.04e-05 | -0.455 ± 0.905 | 0.000333 ± 0.00173 |
| fixed=0.01+jacobi | -3.47 ± 5.2 | -2.04e-06 ± 2.78e-06 | -1.55e-05 ± 3.15e-05 | 1.02 ± 1.52 | 0 ± 0.00146 |
| relative=0.001+jacobi | -1.08 ± 2.51 | 1.04e-05 ± 8.39e-06 | 8.06e-05 ± 4.53e-05 | 0.249 ± 0.5 | 0.000333 ± 0.00227 |
| relative=0.01+jacobi | -5.1 ± 3.93 | -6.11e-06 ± 4.41e-06 | -6.01e-05 ± 1.96e-05 | 1.92 ± 1.05 | -0.000333 ± 0.00173 |
| relative=0.1+jacobi | -4.08 ± 5.24 | -9.53e-06 ± 7.22e-06 | -0.000126 ± 5.54e-05 | 1.45 ± 1.48 | -0.001 ± 0.00236 |

Profile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):

| setting | total s | gradient | power | preconditioner | jvp | vjp | cg | restore |
|---|---|---|---|---|---|---|---|---|
| fixed=0.0001 | 2.33 | 2% | 0% | 0% | 22% | 9% | 32% | 65% |
| fixed=0.001 | 2.54 | 2% | 0% | 0% | 17% | 9% | 27% | 70% |
| fixed=0.01 | 4.09 | 1% | 0% | 0% | 9% | 5% | 14% | 84% |
| relative=0.001 | 3.06 | 2% | 16% | 0% | 14% | 8% | 22% | 59% |
| relative=0.01 | 4.68 | 1% | 9% | 0% | 8% | 4% | 13% | 77% |
| relative=0.1 | 3.67 | 1% | 11% | 0% | 10% | 6% | 16% | 70% |
| fixed=0.0001+jacobi | 2.77 | 2% | 0% | 4% | 15% | 8% | 24% | 70% |
| fixed=0.001+jacobi | 2.08 | 2% | 0% | 4% | 17% | 10% | 28% | 64% |
| fixed=0.01+jacobi | 3.56 | 1% | 0% | 3% | 10% | 6% | 17% | 78% |
| relative=0.001+jacobi | 2.79 | 2% | 15% | 3% | 13% | 7% | 22% | 57% |
| relative=0.01+jacobi | 4.46 | 1% | 9% | 2% | 8% | 5% | 13% | 74% |
| relative=0.1+jacobi | 3.98 | 1% | 11% | 2% | 10% | 5% | 16% | 69% |

#### Probe accuracy context (2 members, fixed probe C=1; test split is small)

| dataset | objective | setting | ensemble minus anchor | ensemble minus independent ensemble |
|---|---|---|---|---|
| breast-cancer | random | fixed=0.0001 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | random | fixed=0.001 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | random | fixed=0.01 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | random | relative=0.001 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | random | relative=0.01 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | random | relative=0.1 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | residual | fixed=0.0001 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | residual | fixed=0.001 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | residual | fixed=0.01 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | residual | relative=0.001 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | residual | relative=0.01 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| breast-cancer | residual | relative=0.1 | 0.00698 ± 0.0165 | -0.00465 ± 0.00791 |
| synthetic | random | fixed=0.0001 | 0.00533 ± 0.00766 | -0.004 ± 0.0112 |
| synthetic | random | fixed=0.001 | 0.00533 ± 0.00766 | -0.004 ± 0.0112 |
| synthetic | random | fixed=0.01 | 0.005 ± 0.00828 | -0.00433 ± 0.0108 |
| synthetic | random | relative=0.001 | 0.00533 ± 0.00766 | -0.004 ± 0.0112 |
| synthetic | random | relative=0.01 | 0.005 ± 0.00828 | -0.00433 ± 0.0108 |
| synthetic | random | relative=0.1 | 0.00533 ± 0.00858 | -0.004 ± 0.011 |
| synthetic | residual | fixed=0.0001 | 0.00633 ± 0.0115 | -0.003 ± 0.0125 |
| synthetic | residual | fixed=0.001 | 0.006 ± 0.0112 | -0.00333 ± 0.0124 |
| synthetic | residual | fixed=0.01 | 0.00667 ± 0.0105 | -0.00267 ± 0.0107 |
| synthetic | residual | relative=0.001 | 0.006 ± 0.0112 | -0.00333 ± 0.0124 |
| synthetic | residual | relative=0.01 | 0.00567 ± 0.00999 | -0.00367 ± 0.0111 |
| synthetic | residual | relative=0.1 | 0.005 ± 0.0106 | -0.00433 ± 0.011 |
