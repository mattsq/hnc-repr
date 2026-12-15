### breast-cancer, members=2

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 1.60e-04 | +1.2 ± 0.8 | -0.1 ± 0.9 | +1.1 ± 0.8 | -0.0 ± 0.7 | 0.000 / 0.000 | 0.827 | 4.5 |
| cka | step_size=0.1,tolerance=0.001 | 1.60e-04 | +1.2 ± 0.8 | -0.1 ± 0.9 | +1.1 ± 0.8 | -0.0 ± 0.7 | 0.000 / 0.000 | 0.827 | 3.0 |
| cka | step_size=0.1,tolerance=0.01 | 1.60e-04 | +1.2 ± 0.8 | -0.1 ± 0.9 | +1.1 ± 0.8 | -0.0 ± 0.7 | 0.000 / 0.000 | 0.827 | 3.7 |
| cka | step_size=0.2,tolerance=0.0001 | 6.60e-04 | +1.1 ± 1.1 | -0.1 ± 1.0 | +0.9 ± 1.2 | -0.3 ± 1.3 | 0.000 / 0.001 | 0.668 | 3.6 |
| cka | step_size=0.2,tolerance=0.001 | 6.97e-04 | +1.2 ± 1.1 | -0.1 ± 1.0 | +0.9 ± 1.2 | -0.3 ± 1.3 | 0.000 / 0.001 | 0.663 | 3.4 |
| cka | step_size=0.2,tolerance=0.01 | 6.97e-04 | +1.2 ± 1.1 | -0.1 ± 1.0 | +0.9 ± 1.2 | -0.3 ± 1.3 | 0.000 / 0.001 | 0.663 | 3.2 |
| duplicate | default | 0.00e+00 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 6.91e-02 | +1.3 ± 1.1 | +0.0 ± 0.0 | +1.2 ± 1.2 | +0.0 ± 0.0 | 0.007 / 0.008 | 0.958 | 1.6 |
| logdet | step_size=0.1,tolerance=0.0001 | 3.10e-04 | +1.1 ± 0.9 | -0.2 ± 0.9 | +1.2 ± 0.6 | +0.0 ± 0.9 | 0.000 / 0.000 | 0.944 | 3.6 |
| logdet | step_size=0.1,tolerance=0.001 | 3.10e-04 | +1.1 ± 0.9 | -0.2 ± 0.9 | +1.2 ± 0.6 | +0.0 ± 0.9 | 0.000 / 0.000 | 0.944 | 3.7 |
| logdet | step_size=0.1,tolerance=0.01 | 3.10e-04 | +1.1 ± 0.9 | -0.2 ± 0.9 | +1.2 ± 0.6 | +0.0 ± 0.9 | 0.000 / 0.000 | 0.944 | 3.5 |
| logdet | step_size=0.2,tolerance=0.0001 | 3.61e-04 | +1.1 ± 0.9 | -0.2 ± 0.9 | +1.2 ± 0.6 | +0.0 ± 0.9 | 0.000 / 0.000 | 0.934 | 4.4 |
| logdet | step_size=0.2,tolerance=0.001 | 1.30e-03 | +1.2 ± 0.9 | -0.1 ± 0.8 | +1.1 ± 0.7 | -0.0 ± 0.8 | 0.003 / 0.002 | 0.875 | 3.3 |
| logdet | step_size=0.2,tolerance=0.01 | 1.30e-03 | +1.2 ± 0.9 | -0.1 ± 0.8 | +1.1 ± 0.7 | -0.0 ± 0.8 | 0.003 / 0.002 | 0.875 | 3.6 |
| random | step_size=0.1,tolerance=0.0001 | 1.94e-05 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 3.2 |
| random | step_size=0.1,tolerance=0.001 | 1.94e-05 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 3.2 |
| random | step_size=0.1,tolerance=0.01 | 1.94e-05 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 3.1 |
| random | step_size=0.2,tolerance=0.0001 | 7.77e-05 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 2.9 |
| random | step_size=0.2,tolerance=0.001 | 7.77e-05 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 2.8 |
| random | step_size=0.2,tolerance=0.01 | 7.77e-05 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 3.6 |
| residual | step_size=0.1,tolerance=0.0001 | 2.96e-04 | +1.0 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.1 ± 0.9 | 0.001 / 0.001 | 0.998 | 4.6 |
| residual | step_size=0.1,tolerance=0.001 | 1.06e-03 | +1.1 ± 0.7 | -0.2 ± 1.0 | +1.2 ± 0.7 | +0.1 ± 0.9 | 0.004 / 0.003 | 0.989 | 4.3 |
| residual | step_size=0.1,tolerance=0.01 | 1.06e-03 | +1.1 ± 0.7 | -0.2 ± 1.0 | +1.2 ± 0.7 | +0.1 ± 0.9 | 0.004 / 0.003 | 0.989 | 4.0 |
| residual | step_size=0.2,tolerance=0.0001 | 3.14e-04 | +1.0 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.1 ± 0.9 | 0.001 / 0.001 | 0.998 | 5.2 |
| residual | step_size=0.2,tolerance=0.001 | 2.47e-03 | +1.2 ± 0.7 | -0.1 ± 1.0 | +1.1 ± 0.8 | -0.0 ± 0.9 | 0.025 / 0.013 | 0.932 | 3.8 |
| residual | step_size=0.2,tolerance=0.01 | 2.70e-03 | +1.2 ± 0.7 | -0.0 ± 1.0 | +1.1 ± 0.8 | -0.0 ± 0.9 | 0.027 / 0.014 | 0.926 | 4.6 |

### breast-cancer, members=4

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 1.60e-04 | +1.4 ± 0.9 | -0.1 ± 0.9 | +1.6 ± 0.9 | -0.2 ± 1.1 | 0.000 / 0.000 | 0.840 | 8.0 |
| cka | step_size=0.1,tolerance=0.001 | 1.60e-04 | +1.4 ± 0.9 | -0.1 ± 0.9 | +1.6 ± 0.9 | -0.2 ± 1.1 | 0.000 / 0.000 | 0.840 | 6.9 |
| cka | step_size=0.1,tolerance=0.01 | 1.60e-04 | +1.4 ± 0.9 | -0.1 ± 0.9 | +1.6 ± 0.9 | -0.2 ± 1.1 | 0.000 / 0.000 | 0.840 | 7.3 |
| cka | step_size=0.2,tolerance=0.0001 | 6.10e-04 | +1.4 ± 0.8 | -0.1 ± 0.8 | +1.5 ± 1.0 | -0.3 ± 1.3 | 0.000 / 0.001 | 0.706 | 7.0 |
| cka | step_size=0.2,tolerance=0.001 | 6.38e-04 | +1.4 ± 0.7 | -0.1 ± 0.8 | +1.5 ± 1.0 | -0.3 ± 1.3 | 0.000 / 0.001 | 0.702 | 6.9 |
| cka | step_size=0.2,tolerance=0.01 | 6.38e-04 | +1.4 ± 0.7 | -0.1 ± 0.8 | +1.5 ± 1.0 | -0.3 ± 1.3 | 0.000 / 0.001 | 0.702 | 6.8 |
| duplicate | default | 0.00e+00 | +1.4 ± 0.9 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 6.73e-02 | +1.6 ± 1.2 | +0.0 ± 0.0 | +1.9 ± 1.4 | +0.0 ± 0.0 | 0.004 / 0.006 | 0.961 | 3.2 |
| logdet | step_size=0.1,tolerance=0.0001 | 3.05e-04 | +1.4 ± 1.0 | -0.2 ± 0.5 | +1.7 ± 1.0 | -0.1 ± 0.6 | 0.000 / 0.000 | 0.944 | 6.7 |
| logdet | step_size=0.1,tolerance=0.001 | 3.05e-04 | +1.4 ± 1.0 | -0.2 ± 0.5 | +1.7 ± 1.0 | -0.1 ± 0.6 | 0.000 / 0.000 | 0.944 | 7.0 |
| logdet | step_size=0.1,tolerance=0.01 | 3.05e-04 | +1.4 ± 1.0 | -0.2 ± 0.5 | +1.7 ± 1.0 | -0.1 ± 0.6 | 0.000 / 0.000 | 0.944 | 6.9 |
| logdet | step_size=0.2,tolerance=0.0001 | 3.63e-04 | +1.5 ± 1.1 | -0.1 ± 0.4 | +1.7 ± 1.0 | -0.2 ± 0.5 | 0.000 / 0.000 | 0.933 | 7.9 |
| logdet | step_size=0.2,tolerance=0.001 | 1.35e-03 | +1.3 ± 1.1 | -0.2 ± 0.4 | +1.6 ± 1.2 | -0.3 ± 0.2 | 0.002 / 0.001 | 0.872 | 7.0 |
| logdet | step_size=0.2,tolerance=0.01 | 1.35e-03 | +1.3 ± 1.1 | -0.2 ± 0.4 | +1.6 ± 1.2 | -0.3 ± 0.2 | 0.002 / 0.001 | 0.872 | 7.8 |
| random | step_size=0.1,tolerance=0.0001 | 1.97e-05 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 6.9 |
| random | step_size=0.1,tolerance=0.001 | 1.97e-05 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 6.7 |
| random | step_size=0.1,tolerance=0.01 | 1.97e-05 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 6.8 |
| random | step_size=0.2,tolerance=0.0001 | 7.91e-05 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 6.1 |
| random | step_size=0.2,tolerance=0.001 | 7.91e-05 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 6.5 |
| random | step_size=0.2,tolerance=0.01 | 7.91e-05 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 7.7 |
| residual | step_size=0.1,tolerance=0.0001 | 3.47e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.6 ± 0.8 | -0.2 ± 0.7 | 0.001 / 0.001 | 0.999 | 9.2 |
| residual | step_size=0.1,tolerance=0.001 | 1.18e-03 | +1.5 ± 1.1 | -0.1 ± 0.9 | +1.7 ± 1.0 | -0.1 ± 0.8 | 0.003 / 0.002 | 0.990 | 7.2 |
| residual | step_size=0.1,tolerance=0.01 | 1.18e-03 | +1.5 ± 1.1 | -0.1 ± 0.9 | +1.7 ± 1.0 | -0.1 ± 0.8 | 0.003 / 0.002 | 0.990 | 7.4 |
| residual | step_size=0.2,tolerance=0.0001 | 3.67e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.8 | -0.2 ± 0.8 | 0.001 / 0.001 | 0.999 | 10.3 |
| residual | step_size=0.2,tolerance=0.001 | 3.25e-03 | +1.5 ± 0.9 | -0.1 ± 0.8 | +1.5 ± 1.0 | -0.4 ± 0.9 | 0.017 / 0.009 | 0.922 | 6.7 |
| residual | step_size=0.2,tolerance=0.01 | 3.40e-03 | +1.5 ± 1.0 | -0.1 ± 0.8 | +1.5 ± 1.0 | -0.3 ± 0.9 | 0.018 / 0.010 | 0.916 | 8.7 |

### synthetic, members=2

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 8.52e-05 | +0.0 ± 0.2 | -1.6 ± 0.7 | -0.2 ± 0.4 | -0.4 ± 0.4 | 0.000 / 0.000 | 0.777 | 5.1 |
| cka | step_size=0.1,tolerance=0.001 | 8.52e-05 | +0.0 ± 0.2 | -1.6 ± 0.7 | -0.2 ± 0.4 | -0.4 ± 0.4 | 0.000 / 0.000 | 0.777 | 3.4 |
| cka | step_size=0.1,tolerance=0.01 | 8.52e-05 | +0.0 ± 0.2 | -1.6 ± 0.7 | -0.2 ± 0.4 | -0.4 ± 0.4 | 0.000 / 0.000 | 0.777 | 3.8 |
| cka | step_size=0.2,tolerance=0.0001 | 3.16e-04 | -0.0 ± 0.1 | -1.6 ± 0.7 | -0.4 ± 0.7 | -0.6 ± 0.3 | 0.001 / 0.001 | 0.604 | 4.4 |
| cka | step_size=0.2,tolerance=0.001 | 4.08e-04 | +0.0 ± 0.1 | -1.6 ± 0.6 | -0.4 ± 0.6 | -0.6 ± 0.3 | 0.001 / 0.002 | 0.581 | 3.9 |
| cka | step_size=0.2,tolerance=0.01 | 4.08e-04 | +0.0 ± 0.1 | -1.6 ± 0.6 | -0.4 ± 0.6 | -0.6 ± 0.3 | 0.001 / 0.002 | 0.581 | 4.1 |
| duplicate | default | 0.00e+00 | -0.0 ± 0.2 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.4 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 9.72e-02 | +1.6 ± 0.6 | +0.0 ± 0.0 | +0.3 ± 0.6 | +0.0 ± 0.0 | 0.058 / 0.062 | 0.889 | 1.8 |
| logdet | step_size=0.1,tolerance=0.0001 | 1.90e-04 | +0.2 ± 0.4 | -1.4 ± 0.9 | -0.7 ± 0.3 | -0.9 ± 0.6 | 0.001 / 0.001 | 0.974 | 4.0 |
| logdet | step_size=0.1,tolerance=0.001 | 3.08e-04 | +0.4 ± 0.6 | -1.2 ± 1.0 | -0.6 ± 0.3 | -0.9 ± 0.6 | 0.002 / 0.002 | 0.969 | 4.0 |
| logdet | step_size=0.1,tolerance=0.01 | 3.08e-04 | +0.4 ± 0.6 | -1.2 ± 1.0 | -0.6 ± 0.3 | -0.9 ± 0.6 | 0.002 / 0.002 | 0.969 | 4.6 |
| logdet | step_size=0.2,tolerance=0.0001 | 2.24e-04 | +0.2 ± 0.4 | -1.4 ± 0.9 | -0.7 ± 0.3 | -0.9 ± 0.6 | 0.001 / 0.001 | 0.968 | 5.1 |
| logdet | step_size=0.2,tolerance=0.001 | 1.58e-03 | +1.1 ± 0.8 | -0.5 ± 1.1 | -0.6 ± 0.4 | -0.9 ± 0.8 | 0.011 / 0.008 | 0.912 | 4.3 |
| logdet | step_size=0.2,tolerance=0.01 | 1.85e-03 | +1.3 ± 0.8 | -0.4 ± 1.2 | -0.6 ± 0.4 | -0.9 ± 0.7 | 0.012 / 0.009 | 0.905 | 5.8 |
| random | step_size=0.1,tolerance=0.0001 | 1.51e-05 | -0.0 ± 0.2 | -1.7 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.3 | 0.000 / 0.000 | 1.000 | 3.4 |
| random | step_size=0.1,tolerance=0.001 | 1.51e-05 | -0.0 ± 0.2 | -1.7 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.3 | 0.000 / 0.000 | 1.000 | 5.3 |
| random | step_size=0.1,tolerance=0.01 | 1.51e-05 | -0.0 ± 0.2 | -1.7 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.3 | 0.000 / 0.000 | 1.000 | 5.4 |
| random | step_size=0.2,tolerance=0.0001 | 6.02e-05 | -0.0 ± 0.2 | -1.6 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.3 | 0.000 / 0.000 | 0.999 | 3.8 |
| random | step_size=0.2,tolerance=0.001 | 6.02e-05 | -0.0 ± 0.2 | -1.6 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.3 | 0.000 / 0.000 | 0.999 | 5.3 |
| random | step_size=0.2,tolerance=0.01 | 6.02e-05 | -0.0 ± 0.2 | -1.6 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.3 | 0.000 / 0.000 | 0.999 | 4.7 |
| residual | step_size=0.1,tolerance=0.0001 | 2.06e-04 | +0.2 ± 0.2 | -1.4 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.4 | 0.001 / 0.001 | 0.999 | 5.4 |
| residual | step_size=0.1,tolerance=0.001 | 9.53e-04 | +0.8 ± 0.3 | -0.8 ± 0.7 | -0.4 ± 0.3 | -0.6 ± 0.4 | 0.008 / 0.006 | 0.989 | 4.0 |
| residual | step_size=0.1,tolerance=0.01 | 9.53e-04 | +0.8 ± 0.3 | -0.8 ± 0.7 | -0.4 ± 0.3 | -0.6 ± 0.4 | 0.008 / 0.006 | 0.989 | 4.3 |
| residual | step_size=0.2,tolerance=0.0001 | 2.18e-04 | +0.2 ± 0.3 | -1.5 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.4 | 0.001 / 0.001 | 0.999 | 6.0 |
| residual | step_size=0.2,tolerance=0.001 | 2.08e-03 | +1.6 ± 1.0 | -0.1 ± 1.0 | -0.2 ± 0.7 | -0.5 ± 0.6 | 0.034 / 0.023 | 0.906 | 4.4 |
| residual | step_size=0.2,tolerance=0.01 | 2.49e-03 | +1.7 ± 1.0 | +0.1 ± 1.0 | -0.1 ± 0.8 | -0.4 ± 0.6 | 0.048 / 0.032 | 0.859 | 5.3 |

### synthetic, members=4

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 8.46e-05 | +0.1 ± 0.3 | -3.5 ± 0.7 | -0.6 ± 0.4 | -0.9 ± 0.4 | 0.000 / 0.000 | 0.776 | 9.2 |
| cka | step_size=0.1,tolerance=0.001 | 8.46e-05 | +0.1 ± 0.3 | -3.5 ± 0.7 | -0.6 ± 0.4 | -0.9 ± 0.4 | 0.000 / 0.000 | 0.776 | 7.9 |
| cka | step_size=0.1,tolerance=0.01 | 8.46e-05 | +0.1 ± 0.3 | -3.5 ± 0.7 | -0.6 ± 0.4 | -0.9 ± 0.4 | 0.000 / 0.000 | 0.776 | 8.8 |
| cka | step_size=0.2,tolerance=0.0001 | 3.22e-04 | +0.2 ± 0.3 | -3.4 ± 0.6 | -0.2 ± 0.5 | -0.5 ± 0.4 | 0.001 / 0.001 | 0.571 | 9.1 |
| cka | step_size=0.2,tolerance=0.001 | 4.17e-04 | +0.2 ± 0.3 | -3.4 ± 0.6 | -0.1 ± 0.4 | -0.4 ± 0.5 | 0.001 / 0.002 | 0.545 | 8.4 |
| cka | step_size=0.2,tolerance=0.01 | 4.17e-04 | +0.2 ± 0.3 | -3.4 ± 0.6 | -0.1 ± 0.4 | -0.4 ± 0.5 | 0.001 / 0.002 | 0.545 | 8.9 |
| duplicate | default | 0.00e+00 | +0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.1 ± 0.4 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 9.58e-02 | +3.6 ± 0.7 | +0.0 ± 0.0 | +0.3 ± 0.6 | +0.0 ± 0.0 | 0.042 / 0.046 | 0.886 | 3.7 |
| logdet | step_size=0.1,tolerance=0.0001 | 1.98e-04 | +0.6 ± 0.4 | -3.0 ± 0.9 | -0.9 ± 0.4 | -1.2 ± 0.4 | 0.001 / 0.001 | 0.976 | 8.1 |
| logdet | step_size=0.1,tolerance=0.001 | 3.78e-04 | +1.0 ± 0.3 | -2.5 ± 0.7 | -0.9 ± 0.4 | -1.3 ± 0.4 | 0.002 / 0.002 | 0.970 | 8.2 |
| logdet | step_size=0.1,tolerance=0.01 | 3.78e-04 | +1.0 ± 0.3 | -2.5 ± 0.7 | -0.9 ± 0.4 | -1.3 ± 0.4 | 0.002 / 0.002 | 0.970 | 8.7 |
| logdet | step_size=0.2,tolerance=0.0001 | 2.20e-04 | +0.6 ± 0.3 | -3.0 ± 0.7 | -0.9 ± 0.4 | -1.3 ± 0.4 | 0.001 / 0.001 | 0.971 | 10.8 |
| logdet | step_size=0.2,tolerance=0.001 | 1.79e-03 | +2.9 ± 0.6 | -0.7 ± 0.8 | -0.8 ± 0.5 | -1.1 ± 0.3 | 0.010 / 0.008 | 0.922 | 8.3 |
| logdet | step_size=0.2,tolerance=0.01 | 2.14e-03 | +3.4 ± 0.8 | -0.2 ± 0.9 | -0.7 ± 0.5 | -1.1 ± 0.3 | 0.011 / 0.009 | 0.914 | 11.4 |
| random | step_size=0.1,tolerance=0.0001 | 1.49e-05 | +0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.1 ± 0.4 | 0.000 / 0.000 | 1.000 | 7.2 |
| random | step_size=0.1,tolerance=0.001 | 1.49e-05 | +0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.1 ± 0.4 | 0.000 / 0.000 | 1.000 | 8.5 |
| random | step_size=0.1,tolerance=0.01 | 1.49e-05 | +0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.1 ± 0.4 | 0.000 / 0.000 | 1.000 | 10.2 |
| random | step_size=0.2,tolerance=0.0001 | 5.99e-05 | +0.0 ± 0.3 | -3.6 ± 0.9 | -0.7 ± 0.4 | -1.1 ± 0.3 | 0.000 / 0.000 | 0.999 | 6.7 |
| random | step_size=0.2,tolerance=0.001 | 5.99e-05 | +0.0 ± 0.3 | -3.6 ± 0.9 | -0.7 ± 0.4 | -1.1 ± 0.3 | 0.000 / 0.000 | 0.999 | 9.4 |
| random | step_size=0.2,tolerance=0.01 | 5.99e-05 | +0.0 ± 0.3 | -3.6 ± 0.9 | -0.7 ± 0.4 | -1.1 ± 0.3 | 0.000 / 0.000 | 0.999 | 10.0 |
| residual | step_size=0.1,tolerance=0.0001 | 2.06e-04 | +0.3 ± 0.3 | -3.2 ± 0.8 | -0.7 ± 0.4 | -1.0 ± 0.4 | 0.001 / 0.001 | 0.999 | 10.4 |
| residual | step_size=0.1,tolerance=0.001 | 9.24e-04 | +1.3 ± 0.2 | -2.3 ± 0.8 | -0.7 ± 0.5 | -1.0 ± 0.3 | 0.007 / 0.005 | 0.991 | 8.0 |
| residual | step_size=0.1,tolerance=0.01 | 9.24e-04 | +1.3 ± 0.2 | -2.3 ± 0.8 | -0.7 ± 0.5 | -1.0 ± 0.3 | 0.007 / 0.005 | 0.991 | 8.4 |
| residual | step_size=0.2,tolerance=0.0001 | 2.18e-04 | +0.3 ± 0.2 | -3.3 ± 0.7 | -0.7 ± 0.4 | -1.1 ± 0.3 | 0.001 / 0.001 | 0.999 | 12.5 |
| residual | step_size=0.2,tolerance=0.001 | 2.12e-03 | +2.1 ± 0.7 | -1.5 ± 1.1 | -0.5 ± 0.8 | -0.9 ± 0.3 | 0.025 / 0.017 | 0.936 | 9.0 |
| residual | step_size=0.2,tolerance=0.01 | 2.62e-03 | +2.4 ± 0.7 | -1.2 ± 1.2 | -0.5 ± 0.9 | -0.8 ± 0.4 | 0.035 / 0.024 | 0.897 | 10.2 |

### Paired method differences (accuracy points, config-averaged per seed, 95% CI over seeds)

| comparison | dataset | members | labels | difference |
|---|---|---|---|---|
| cka-random | breast-cancer | 2 | full | +0.07 ± 0.35 |
| cka-random | breast-cancer | 2 | l64 | -0.10 ± 0.73 |
| cka-random | breast-cancer | 4 | full | +0.02 ± 0.23 |
| cka-random | breast-cancer | 4 | l64 | -0.10 ± 0.49 |
| cka-random | synthetic | 2 | full | +0.04 ± 0.20 |
| cka-random | synthetic | 2 | l64 | +0.05 ± 0.27 |
| cka-random | synthetic | 4 | full | +0.13 ± 0.25 |
| cka-random | synthetic | 4 | l64 | +0.39 ± 0.15 |
| independent-duplicate | breast-cancer | 2 | full | +0.16 ± 0.79 |
| independent-duplicate | breast-cancer | 2 | l64 | +0.05 ± 0.86 |
| independent-duplicate | breast-cancer | 4 | full | +0.12 ± 0.71 |
| independent-duplicate | breast-cancer | 4 | l64 | +0.19 ± 0.77 |
| independent-duplicate | synthetic | 2 | full | +1.64 ± 0.78 |
| independent-duplicate | synthetic | 2 | l64 | +0.59 ± 0.36 |
| independent-duplicate | synthetic | 4 | full | +3.58 ± 0.81 |
| independent-duplicate | synthetic | 4 | l64 | +1.06 ± 0.36 |
| logdet-cka | breast-cancer | 2 | full | -0.05 ± 0.40 |
| logdet-cka | breast-cancer | 2 | l64 | +0.15 ± 0.87 |
| logdet-cka | breast-cancer | 4 | full | -0.05 ± 0.43 |
| logdet-cka | breast-cancer | 4 | l64 | +0.10 ± 0.78 |
| logdet-cka | synthetic | 2 | full | +0.60 ± 0.55 |
| logdet-cka | synthetic | 2 | l64 | -0.39 ± 0.48 |
| logdet-cka | synthetic | 4 | full | +1.46 ± 0.20 |
| logdet-cka | synthetic | 4 | l64 | -0.53 ± 0.27 |
| logdet-random | breast-cancer | 2 | full | +0.02 ± 0.23 |
| logdet-random | breast-cancer | 2 | l64 | +0.05 ± 0.26 |
| logdet-random | breast-cancer | 4 | full | -0.04 ± 0.28 |
| logdet-random | breast-cancer | 4 | l64 | +0.00 ± 0.33 |
| logdet-random | synthetic | 2 | full | +0.64 ± 0.40 |
| logdet-random | synthetic | 2 | l64 | -0.34 ± 0.34 |
| logdet-random | synthetic | 4 | full | +1.59 ± 0.38 |
| logdet-random | synthetic | 4 | l64 | -0.14 ± 0.26 |
| random-duplicate | breast-cancer | 2 | full | +0.00 ± 0.00 |
| random-duplicate | breast-cancer | 2 | l64 | +0.00 ± 0.10 |
| random-duplicate | breast-cancer | 4 | full | -0.02 ± 0.06 |
| random-duplicate | breast-cancer | 4 | l64 | +0.00 ± 0.00 |
| random-duplicate | synthetic | 2 | full | -0.00 ± 0.03 |
| random-duplicate | synthetic | 2 | l64 | +0.01 ± 0.07 |
| random-duplicate | synthetic | 4 | full | +0.01 ± 0.07 |
| random-duplicate | synthetic | 4 | l64 | -0.01 ± 0.07 |
| residual-cka | breast-cancer | 2 | full | -0.06 ± 0.31 |
| residual-cka | breast-cancer | 2 | l64 | +0.14 ± 0.57 |
| residual-cka | breast-cancer | 4 | full | +0.02 ± 0.25 |
| residual-cka | breast-cancer | 4 | l64 | +0.05 ± 0.42 |
| residual-cka | synthetic | 2 | full | +0.85 ± 0.37 |
| residual-cka | synthetic | 2 | l64 | -0.02 ± 0.30 |
| residual-cka | synthetic | 4 | full | +1.14 ± 0.43 |
| residual-cka | synthetic | 4 | l64 | -0.30 ± 0.31 |
| residual-duplicate | breast-cancer | 2 | full | +0.00 ± 0.19 |
| residual-duplicate | breast-cancer | 2 | l64 | +0.04 ± 0.29 |
| residual-duplicate | breast-cancer | 4 | full | +0.02 ± 0.19 |
| residual-duplicate | breast-cancer | 4 | l64 | -0.06 ± 0.13 |
| residual-duplicate | synthetic | 2 | full | +0.88 ± 0.54 |
| residual-duplicate | synthetic | 2 | l64 | +0.04 ± 0.28 |
| residual-duplicate | synthetic | 4 | full | +1.28 ± 0.33 |
| residual-duplicate | synthetic | 4 | l64 | +0.08 ± 0.22 |
| residual-logdet | breast-cancer | 2 | full | -0.02 ± 0.29 |
| residual-logdet | breast-cancer | 2 | l64 | -0.01 ± 0.31 |
| residual-logdet | breast-cancer | 4 | full | +0.08 ± 0.35 |
| residual-logdet | breast-cancer | 4 | l64 | -0.06 ± 0.36 |
| residual-logdet | synthetic | 2 | full | +0.25 ± 0.79 |
| residual-logdet | synthetic | 2 | l64 | +0.37 ± 0.32 |
| residual-logdet | synthetic | 4 | full | -0.32 ± 0.50 |
| residual-logdet | synthetic | 4 | l64 | +0.23 ± 0.27 |
| residual-random | breast-cancer | 2 | full | +0.00 ± 0.19 |
| residual-random | breast-cancer | 2 | l64 | +0.04 ± 0.25 |
| residual-random | breast-cancer | 4 | full | +0.04 ± 0.16 |
| residual-random | breast-cancer | 4 | l64 | -0.06 ± 0.13 |
| residual-random | synthetic | 2 | full | +0.89 ± 0.55 |
| residual-random | synthetic | 2 | l64 | +0.03 ± 0.25 |
| residual-random | synthetic | 4 | full | +1.27 ± 0.34 |
| residual-random | synthetic | 4 | l64 | +0.09 ± 0.26 |

### Best mean gain over anchor within a held-out drift budget (descriptive, config chosen on the same seeds)

| dataset | members | labels | method | MSE <= 1e-4 | MSE <= 0.001 | MSE <= 0.01 | MSE <= 0.1 |
|---|---|---|---|---|---|---|---|
| breast-cancer | 2 | full | cka | - | +1.2 ± 0.8 | +1.2 ± 0.8 | +1.2 ± 0.8 |
| breast-cancer | 2 | l64 | cka | - | +1.1 ± 0.8 | +1.1 ± 0.8 | +1.1 ± 0.8 |
| breast-cancer | 2 | full | duplicate | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 |
| breast-cancer | 2 | l64 | duplicate | +1.1 ± 0.4 | +1.1 ± 0.4 | +1.1 ± 0.4 | +1.1 ± 0.4 |
| breast-cancer | 2 | full | independent | - | - | - | +1.3 ± 1.1 |
| breast-cancer | 2 | l64 | independent | - | - | - | +1.2 ± 1.2 |
| breast-cancer | 2 | full | logdet | - | +1.1 ± 0.9 | +1.2 ± 0.9 | +1.2 ± 0.9 |
| breast-cancer | 2 | l64 | logdet | - | +1.2 ± 0.6 | +1.2 ± 0.6 | +1.2 ± 0.6 |
| breast-cancer | 2 | full | random | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 |
| breast-cancer | 2 | l64 | random | +1.1 ± 0.5 | +1.1 ± 0.5 | +1.1 ± 0.5 | +1.1 ± 0.5 |
| breast-cancer | 2 | full | residual | - | +1.0 ± 0.7 | +1.2 ± 0.7 | +1.2 ± 0.7 |
| breast-cancer | 2 | l64 | residual | - | +1.1 ± 0.5 | +1.2 ± 0.7 | +1.2 ± 0.7 |
| breast-cancer | 4 | full | cka | - | +1.4 ± 0.9 | +1.4 ± 0.9 | +1.4 ± 0.9 |
| breast-cancer | 4 | l64 | cka | - | +1.6 ± 0.9 | +1.6 ± 0.9 | +1.6 ± 0.9 |
| breast-cancer | 4 | full | duplicate | +1.4 ± 0.9 | +1.4 ± 0.9 | +1.4 ± 0.9 | +1.4 ± 0.9 |
| breast-cancer | 4 | l64 | duplicate | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 |
| breast-cancer | 4 | full | independent | - | - | - | +1.6 ± 1.2 |
| breast-cancer | 4 | l64 | independent | - | - | - | +1.9 ± 1.4 |
| breast-cancer | 4 | full | logdet | - | +1.5 ± 1.1 | +1.5 ± 1.1 | +1.5 ± 1.1 |
| breast-cancer | 4 | l64 | logdet | - | +1.7 ± 1.0 | +1.7 ± 1.0 | +1.7 ± 1.0 |
| breast-cancer | 4 | full | random | +1.4 ± 1.0 | +1.4 ± 1.0 | +1.4 ± 1.0 | +1.4 ± 1.0 |
| breast-cancer | 4 | l64 | random | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 |
| breast-cancer | 4 | full | residual | - | +1.4 ± 1.0 | +1.5 ± 0.9 | +1.5 ± 0.9 |
| breast-cancer | 4 | l64 | residual | - | +1.7 ± 0.8 | +1.7 ± 1.0 | +1.7 ± 1.0 |
| synthetic | 2 | full | cka | +0.0 ± 0.2 | +0.0 ± 0.2 | +0.0 ± 0.2 | +0.0 ± 0.2 |
| synthetic | 2 | l64 | cka | -0.2 ± 0.4 | -0.2 ± 0.4 | -0.2 ± 0.4 | -0.2 ± 0.4 |
| synthetic | 2 | full | duplicate | -0.0 ± 0.2 | -0.0 ± 0.2 | -0.0 ± 0.2 | -0.0 ± 0.2 |
| synthetic | 2 | l64 | duplicate | -0.3 ± 0.2 | -0.3 ± 0.2 | -0.3 ± 0.2 | -0.3 ± 0.2 |
| synthetic | 2 | full | independent | - | - | - | +1.6 ± 0.6 |
| synthetic | 2 | l64 | independent | - | - | - | +0.3 ± 0.6 |
| synthetic | 2 | full | logdet | - | +0.4 ± 0.6 | +1.3 ± 0.8 | +1.3 ± 0.8 |
| synthetic | 2 | l64 | logdet | - | -0.6 ± 0.3 | -0.6 ± 0.4 | -0.6 ± 0.4 |
| synthetic | 2 | full | random | -0.0 ± 0.2 | -0.0 ± 0.2 | -0.0 ± 0.2 | -0.0 ± 0.2 |
| synthetic | 2 | l64 | random | -0.3 ± 0.3 | -0.3 ± 0.3 | -0.3 ± 0.3 | -0.3 ± 0.3 |
| synthetic | 2 | full | residual | - | +0.8 ± 0.3 | +1.7 ± 1.0 | +1.7 ± 1.0 |
| synthetic | 2 | l64 | residual | - | -0.3 ± 0.3 | -0.1 ± 0.8 | -0.1 ± 0.8 |
| synthetic | 4 | full | cka | +0.1 ± 0.3 | +0.2 ± 0.3 | +0.2 ± 0.3 | +0.2 ± 0.3 |
| synthetic | 4 | l64 | cka | -0.6 ± 0.4 | -0.1 ± 0.4 | -0.1 ± 0.4 | -0.1 ± 0.4 |
| synthetic | 4 | full | duplicate | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 |
| synthetic | 4 | l64 | duplicate | -0.7 ± 0.4 | -0.7 ± 0.4 | -0.7 ± 0.4 | -0.7 ± 0.4 |
| synthetic | 4 | full | independent | - | - | - | +3.6 ± 0.7 |
| synthetic | 4 | l64 | independent | - | - | - | +0.3 ± 0.6 |
| synthetic | 4 | full | logdet | - | +1.0 ± 0.3 | +3.4 ± 0.8 | +3.4 ± 0.8 |
| synthetic | 4 | l64 | logdet | - | -0.9 ± 0.4 | -0.7 ± 0.5 | -0.7 ± 0.5 |
| synthetic | 4 | full | random | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 |
| synthetic | 4 | l64 | random | -0.7 ± 0.4 | -0.7 ± 0.4 | -0.7 ± 0.4 | -0.7 ± 0.4 |
| synthetic | 4 | full | residual | - | +1.3 ± 0.2 | +2.4 ± 0.7 | +2.4 ± 0.7 |
| synthetic | 4 | l64 | residual | - | -0.7 ± 0.5 | -0.5 ± 0.9 | -0.5 ± 0.9 |

### Paired differences per config (accuracy points, 95% CI over seeds)

| comparison | dataset | members | labels | config | difference |
|---|---|---|---|---|---|
| logdet-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.12 ± 0.18 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.12 ± 0.18 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.12 ± 0.18 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.69 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.05 ± 0.64 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +0.05 ± 0.64 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | +0.07 ± 0.60 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.07 ± 0.60 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.07 ± 0.60 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.28 ± 1.14 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.21 ± 1.23 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.21 ± 1.23 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.07 ± 0.38 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.07 ± 0.38 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.07 ± 0.38 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.02 ± 0.57 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | -0.07 ± 0.49 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -0.07 ± 0.49 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.09 ± 0.51 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.09 ± 0.51 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.09 ± 0.51 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | +0.16 ± 0.82 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.09 ± 1.17 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | +0.09 ± 1.17 |
| logdet-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.21 ± 0.35 |
| logdet-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +0.39 ± 0.55 |
| logdet-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +0.39 ± 0.55 |
| logdet-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.25 ± 0.44 |
| logdet-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.11 ± 0.82 |
| logdet-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +1.25 ± 0.85 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.50 ± 0.41 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.47 ± 0.43 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.47 ± 0.43 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.33 ± 0.61 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.28 ± 0.66 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.28 ± 0.60 |
| logdet-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.50 ± 0.14 |
| logdet-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +0.95 ± 0.12 |
| logdet-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +0.95 ± 0.12 |
| logdet-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.45 ± 0.24 |
| logdet-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +2.74 ± 0.58 |
| logdet-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +3.17 ± 0.74 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.33 ± 0.20 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.38 ± 0.21 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.38 ± 0.21 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.72 ± 0.21 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.68 ± 0.49 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.67 ± 0.54 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.19 ± 0.92 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.19 ± 0.92 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.19 ± 0.92 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.16 ± 0.86 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | -0.07 ± 0.78 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | -0.07 ± 0.78 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | +0.02 ± 0.92 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.02 ± 0.92 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.02 ± 0.92 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.02 ± 0.92 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.05 ± 0.85 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.05 ± 0.85 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.19 ± 0.53 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.19 ± 0.53 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.19 ± 0.53 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | -0.09 ± 0.44 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | -0.21 ± 0.44 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -0.21 ± 0.44 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.14 ± 0.63 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.14 ± 0.63 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.14 ± 0.63 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.19 ± 0.51 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.26 ± 0.21 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.26 ± 0.21 |
| logdet-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | -1.40 ± 0.92 |
| logdet-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | -1.21 ± 1.01 |
| logdet-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | -1.21 ± 1.01 |
| logdet-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | -1.37 ± 0.88 |
| logdet-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | -0.50 ± 1.14 |
| logdet-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | -0.35 ± 1.19 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.93 ± 0.55 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.90 ± 0.56 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.90 ± 0.56 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.95 ± 0.60 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.90 ± 0.79 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.90 ± 0.75 |
| logdet-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | -2.98 ± 0.87 |
| logdet-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | -2.53 ± 0.74 |
| logdet-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | -2.53 ± 0.74 |
| logdet-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | -2.96 ± 0.72 |
| logdet-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | -0.66 ± 0.79 |
| logdet-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | -0.22 ± 0.90 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -1.23 ± 0.38 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -1.27 ± 0.39 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -1.27 ± 0.39 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -1.26 ± 0.35 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -1.10 ± 0.32 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | -1.09 ± 0.32 |
| logdet-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.24 |
| logdet-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.02 ± 0.24 |
| logdet-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.02 ± 0.24 |
| logdet-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.00 ± 0.23 |
| logdet-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.09 ± 0.26 |
| logdet-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +0.09 ± 0.26 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | +0.07 ± 0.22 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.07 ± 0.22 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.07 ± 0.22 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.07 ± 0.22 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.00 ± 0.37 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.00 ± 0.37 |
| logdet-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.05 ± 0.22 |
| logdet-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.05 ± 0.22 |
| logdet-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.05 ± 0.22 |
| logdet-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.05 ± 0.39 |
| logdet-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | -0.07 ± 0.32 |
| logdet-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -0.07 ± 0.32 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.05 ± 0.16 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.05 ± 0.16 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.05 ± 0.16 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | +0.00 ± 0.27 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.07 ± 0.64 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.07 ± 0.64 |
| logdet-random | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.26 ± 0.25 |
| logdet-random | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +0.45 ± 0.46 |
| logdet-random | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +0.45 ± 0.46 |
| logdet-random | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.26 ± 0.22 |
| logdet-random | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.13 ± 0.73 |
| logdet-random | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +1.28 ± 0.72 |
| logdet-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.36 ± 0.30 |
| logdet-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.33 ± 0.29 |
| logdet-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.33 ± 0.29 |
| logdet-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.38 ± 0.35 |
| logdet-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.33 ± 0.50 |
| logdet-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.33 ± 0.45 |
| logdet-random | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.58 ± 0.07 |
| logdet-random | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +1.03 ± 0.21 |
| logdet-random | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +1.03 ± 0.21 |
| logdet-random | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.62 ± 0.23 |
| logdet-random | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +2.92 ± 0.82 |
| logdet-random | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +3.36 ± 0.97 |
| logdet-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.17 ± 0.23 |
| logdet-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.21 ± 0.23 |
| logdet-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.21 ± 0.23 |
| logdet-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.19 ± 0.22 |
| logdet-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.03 ± 0.38 |
| logdet-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.02 ± 0.43 |
| residual-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.16 ± 0.13 |
| residual-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.12 ± 0.18 |
| residual-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.12 ± 0.18 |
| residual-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.09 ± 0.63 |
| residual-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.05 ± 0.53 |
| residual-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +0.07 ± 0.51 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.47 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.12 ± 0.42 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.12 ± 0.42 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.19 ± 0.99 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.23 ± 0.68 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.23 ± 0.68 |
| residual-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.19 |
| residual-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | +0.02 ± 0.28 |
| residual-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | +0.02 ± 0.28 |
| residual-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.00 ± 0.32 |
| residual-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | +0.07 ± 0.33 |
| residual-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | +0.05 ± 0.39 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.00 ± 0.48 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.09 ± 0.34 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.09 ± 0.34 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | +0.14 ± 0.59 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.05 ± 0.42 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | +0.00 ± 0.48 |
| residual-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.17 ± 0.23 |
| residual-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +0.78 ± 0.41 |
| residual-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +0.78 ± 0.41 |
| residual-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.16 ± 0.27 |
| residual-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.54 ± 0.93 |
| residual-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +1.67 ± 0.96 |
| residual-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.16 ± 0.26 |
| residual-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.18 ± 0.34 |
| residual-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.18 ± 0.34 |
| residual-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.04 ± 0.42 |
| residual-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.16 ± 0.55 |
| residual-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.22 ± 0.53 |
| residual-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.23 ± 0.16 |
| residual-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +1.16 ± 0.32 |
| residual-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +1.16 ± 0.32 |
| residual-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.12 ± 0.28 |
| residual-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +1.94 ± 0.93 |
| residual-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +2.22 ± 0.95 |
| residual-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.14 ± 0.18 |
| residual-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.13 ± 0.16 |
| residual-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.13 ± 0.16 |
| residual-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.54 ± 0.19 |
| residual-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.43 ± 0.66 |
| residual-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.42 ± 0.71 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.07 ± 0.16 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.02 ± 0.24 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.02 ± 0.24 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.07 ± 0.16 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.09 ± 0.28 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +0.12 ± 0.23 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.12 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.12 ± 0.29 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.12 ± 0.29 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.12 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.02 ± 0.51 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.02 ± 0.51 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | +0.02 ± 0.31 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | +0.02 ± 0.31 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.00 ± 0.10 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | +0.05 ± 0.24 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | +0.02 ± 0.28 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.05 ± 0.08 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.05 ± 0.16 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.05 ± 0.16 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.21 ± 0.31 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.16 ± 0.30 |
| residual-duplicate | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.21 ± 0.13 |
| residual-duplicate | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +0.82 ± 0.47 |
| residual-duplicate | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +0.82 ± 0.47 |
| residual-duplicate | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.18 ± 0.15 |
| residual-duplicate | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.58 ± 1.19 |
| residual-duplicate | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +1.71 ± 1.22 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.01 ± 0.13 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.03 ± 0.19 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.03 ± 0.19 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.01 ± 0.13 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.13 ± 0.65 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.19 ± 0.69 |
| residual-duplicate | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.33 ± 0.12 |
| residual-duplicate | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +1.26 ± 0.29 |
| residual-duplicate | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +1.26 ± 0.29 |
| residual-duplicate | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.29 ± 0.13 |
| residual-duplicate | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +2.12 ± 0.81 |
| residual-duplicate | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +2.40 ± 0.74 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.02 ± 0.05 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.03 ± 0.17 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.03 ± 0.17 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.11 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.21 ± 0.49 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | +0.22 ± 0.57 |
| residual-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.23 ± 0.91 |
| residual-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.19 ± 1.02 |
| residual-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.19 ± 1.02 |
| residual-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.23 ± 0.91 |
| residual-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | -0.07 ± 1.01 |
| residual-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | -0.05 ± 0.95 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.07 ± 0.89 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.07 ± 0.88 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.07 ± 0.88 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.07 ± 0.89 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.02 ± 0.90 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.02 ± 0.90 |
| residual-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.14 ± 0.72 |
| residual-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.09 ± 0.95 |
| residual-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.09 ± 0.95 |
| residual-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | -0.12 ± 0.66 |
| residual-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | -0.07 ± 0.83 |
| residual-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -0.09 ± 0.84 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.23 ± 0.74 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.14 ± 0.79 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.14 ± 0.79 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.21 ± 0.78 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.40 ± 0.92 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.35 ± 0.87 |
| residual-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | -1.44 ± 0.84 |
| residual-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | -0.83 ± 0.69 |
| residual-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | -0.83 ± 0.69 |
| residual-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | -1.47 ± 0.82 |
| residual-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | -0.07 ± 0.98 |
| residual-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +0.07 ± 1.03 |
| residual-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.60 ± 0.42 |
| residual-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.62 ± 0.41 |
| residual-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.62 ± 0.41 |
| residual-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.58 ± 0.38 |
| residual-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.46 ± 0.57 |
| residual-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.40 ± 0.62 |
| residual-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | -3.25 ± 0.78 |
| residual-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | -2.32 ± 0.82 |
| residual-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | -2.32 ± 0.82 |
| residual-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | -3.29 ± 0.75 |
| residual-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | -1.46 ± 1.06 |
| residual-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | -1.18 ± 1.22 |
| residual-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -1.04 ± 0.35 |
| residual-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -1.03 ± 0.32 |
| residual-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -1.03 ± 0.32 |
| residual-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -1.08 ± 0.33 |
| residual-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.85 ± 0.33 |
| residual-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.84 ± 0.39 |
| residual-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.07 ± 0.16 |
| residual-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.02 ± 0.24 |
| residual-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.02 ± 0.24 |
| residual-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.07 ± 0.16 |
| residual-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.09 ± 0.28 |
| residual-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +0.12 ± 0.23 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.12 ± 0.23 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.12 ± 0.23 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.02 ± 0.48 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.02 ± 0.48 |
| residual-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | +0.00 ± 0.00 |
| residual-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | +0.05 ± 0.30 |
| residual-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | +0.05 ± 0.30 |
| residual-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.02 ± 0.06 |
| residual-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | +0.07 ± 0.22 |
| residual-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | +0.05 ± 0.24 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.05 ± 0.08 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.05 ± 0.16 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.05 ± 0.16 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.21 ± 0.31 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.16 ± 0.30 |
| residual-random | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.23 ± 0.14 |
| residual-random | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +0.84 ± 0.48 |
| residual-random | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +0.84 ± 0.48 |
| residual-random | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.16 ± 0.17 |
| residual-random | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.56 ± 1.19 |
| residual-random | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +1.70 ± 1.22 |
| residual-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.12 |
| residual-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.04 ± 0.16 |
| residual-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.04 ± 0.16 |
| residual-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.01 ± 0.11 |
| residual-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.11 ± 0.64 |
| residual-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.17 ± 0.68 |
| residual-random | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.32 ± 0.11 |
| residual-random | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +1.24 ± 0.32 |
| residual-random | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +1.24 ± 0.32 |
| residual-random | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.29 ± 0.14 |
| residual-random | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +2.12 ± 0.82 |
| residual-random | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +2.40 ± 0.74 |
| residual-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.02 ± 0.12 |
| residual-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.03 ± 0.18 |
| residual-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.03 ± 0.18 |
| residual-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.00 ± 0.12 |
| residual-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.22 ± 0.52 |
| residual-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | +0.23 ± 0.60 |
