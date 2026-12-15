### breast-cancer, members=2

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 5.15e-04 | +1.2 ± 0.7 | -0.1 ± 0.9 | +1.0 ± 0.9 | -0.1 ± 1.0 | 0.000 / 0.001 | 0.759 | 9.5 |
| cka | step_size=0.1,tolerance=0.001 | 3.56e-03 | +0.7 ± 0.9 | -0.6 ± 1.2 | +0.5 ± 1.1 | -0.6 ± 1.1 | 0.004 / 0.004 | 0.650 | 6.4 |
| cka | step_size=0.1,tolerance=0.01 | 1.64e-02 | -0.0 ± 0.9 | -1.3 ± 1.3 | +0.0 ± 1.2 | -1.1 ± 1.5 | 0.015 / 0.017 | 0.516 | 4.9 |
| cka | step_size=0.2,tolerance=0.0001 | 5.26e-04 | +1.2 ± 0.8 | -0.0 ± 1.0 | +1.1 ± 0.9 | -0.1 ± 1.1 | 0.000 / 0.001 | 0.760 | 9.3 |
| cka | step_size=0.2,tolerance=0.001 | 3.60e-03 | +0.7 ± 0.9 | -0.6 ± 1.3 | +0.6 ± 1.1 | -0.5 ± 1.1 | 0.004 / 0.004 | 0.644 | 9.5 |
| cka | step_size=0.2,tolerance=0.01 | 2.54e-02 | +0.1 ± 1.4 | -1.2 ± 0.8 | -0.1 ± 0.9 | -1.2 ± 0.5 | 0.061 / 0.062 | 0.286 | 5.7 |
| duplicate | default | 0.00e+00 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 6.91e-02 | +1.3 ± 1.1 | +0.0 ± 0.0 | +1.2 ± 1.2 | +0.0 ± 0.0 | 0.007 / 0.008 | 0.958 | 1.7 |
| logdet | step_size=0.1,tolerance=0.0001 | 3.01e-04 | +1.0 ± 0.7 | -0.3 ± 1.0 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 0.980 | 9.1 |
| logdet | step_size=0.1,tolerance=0.001 | 2.89e-03 | +1.2 ± 0.9 | -0.1 ± 0.8 | +1.2 ± 0.7 | +0.0 ± 0.7 | 0.005 / 0.004 | 0.915 | 7.0 |
| logdet | step_size=0.1,tolerance=0.01 | 2.00e-02 | +1.3 ± 1.1 | -0.0 ± 0.3 | +1.3 ± 1.0 | +0.1 ± 0.4 | 0.050 / 0.035 | 0.816 | 4.9 |
| logdet | step_size=0.2,tolerance=0.0001 | 3.09e-04 | +1.0 ± 0.8 | -0.3 ± 1.0 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 0.979 | 11.9 |
| logdet | step_size=0.2,tolerance=0.001 | 2.93e-03 | +1.2 ± 0.9 | -0.1 ± 0.9 | +1.1 ± 0.7 | -0.0 ± 0.7 | 0.006 / 0.004 | 0.909 | 9.2 |
| logdet | step_size=0.2,tolerance=0.01 | 2.93e-02 | +1.2 ± 1.1 | -0.0 ± 0.2 | +1.3 ± 1.1 | +0.2 ± 0.3 | 0.081 / 0.056 | 0.782 | 10.4 |
| perturb_restore | step_size=0.1,tolerance=0.0001 | 1.88e-04 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.1 ± 0.9 | 0.000 / 0.000 | 1.000 | 1.5 |
| perturb_restore | step_size=0.1,tolerance=0.001 | 1.88e-04 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.1 ± 0.9 | 0.000 / 0.000 | 1.000 | 1.7 |
| perturb_restore | step_size=0.1,tolerance=0.01 | 1.88e-04 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.1 ± 0.9 | 0.000 / 0.000 | 1.000 | 1.6 |
| perturb_restore | step_size=0.2,tolerance=0.0001 | 3.21e-04 | +1.1 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 2.9 |
| perturb_restore | step_size=0.2,tolerance=0.001 | 7.56e-04 | +1.1 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 1.5 |
| perturb_restore | step_size=0.2,tolerance=0.01 | 7.56e-04 | +1.1 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 2.1 |
| random | step_size=0.1,tolerance=0.0001 | 1.24e-04 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.1 ± 0.9 | 0.000 / 0.000 | 1.000 | 3.4 |
| random | step_size=0.1,tolerance=0.001 | 1.24e-04 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.1 ± 0.9 | 0.000 / 0.000 | 1.000 | 4.1 |
| random | step_size=0.1,tolerance=0.01 | 1.24e-04 | +1.1 ± 0.7 | -0.2 ± 0.8 | +1.1 ± 0.4 | -0.1 ± 0.9 | 0.000 / 0.000 | 1.000 | 4.2 |
| random | step_size=0.2,tolerance=0.0001 | 4.41e-04 | +1.1 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 3.8 |
| random | step_size=0.2,tolerance=0.001 | 4.96e-04 | +1.1 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 3.9 |
| random | step_size=0.2,tolerance=0.01 | 4.96e-04 | +1.1 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.000 / 0.000 | 1.000 | 4.7 |
| residual | step_size=0.1,tolerance=0.0001 | 2.43e-04 | +1.1 ± 0.7 | -0.2 ± 1.0 | +1.1 ± 0.5 | -0.1 ± 0.8 | 0.001 / 0.000 | 1.000 | 19.4 |
| residual | step_size=0.1,tolerance=0.001 | 2.43e-03 | +1.0 ± 0.8 | -0.3 ± 1.1 | +1.0 ± 0.5 | -0.1 ± 0.9 | 0.010 / 0.006 | 0.978 | 19.9 |
| residual | step_size=0.1,tolerance=0.01 | 1.44e-02 | +0.6 ± 0.9 | -0.7 ± 0.8 | +0.6 ± 0.7 | -0.6 ± 1.1 | 0.369 / 0.205 | 0.347 | 4.1 |
| residual | step_size=0.2,tolerance=0.0001 | 2.68e-04 | +1.1 ± 0.7 | -0.2 ± 0.9 | +1.1 ± 0.5 | -0.0 ± 0.9 | 0.001 / 0.000 | 1.000 | 20.6 |
| residual | step_size=0.2,tolerance=0.001 | 2.55e-03 | +0.9 ± 0.8 | -0.3 ± 1.0 | +1.1 ± 0.5 | -0.0 ± 1.0 | 0.009 / 0.005 | 0.982 | 20.6 |
| residual | step_size=0.2,tolerance=0.01 | 2.07e-02 | +0.4 ± 0.9 | -0.9 ± 0.8 | +0.0 ± 1.0 | -1.1 ± 0.5 | 0.830 / 0.562 | 0.104 | 5.0 |

### breast-cancer, members=4

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 5.31e-04 | +1.4 ± 0.9 | -0.2 ± 0.9 | +1.5 ± 0.8 | -0.3 ± 1.2 | 0.000 / 0.000 | 0.798 | 17.8 |
| cka | step_size=0.1,tolerance=0.001 | 3.59e-03 | +1.4 ± 0.6 | -0.1 ± 0.9 | +1.2 ± 0.8 | -0.7 ± 1.0 | 0.004 / 0.004 | 0.614 | 12.6 |
| cka | step_size=0.1,tolerance=0.01 | 1.33e-02 | +1.1 ± 0.2 | -0.5 ± 1.3 | +1.0 ± 0.3 | -0.8 ± 1.4 | 0.014 / 0.015 | 0.421 | 9.1 |
| cka | step_size=0.2,tolerance=0.0001 | 5.26e-04 | +1.4 ± 0.9 | -0.2 ± 0.9 | +1.5 ± 0.8 | -0.3 ± 1.1 | 0.000 / 0.000 | 0.794 | 19.0 |
| cka | step_size=0.2,tolerance=0.001 | 3.67e-03 | +1.4 ± 0.6 | -0.1 ± 1.0 | +1.3 ± 0.8 | -0.5 ± 1.0 | 0.004 / 0.004 | 0.608 | 18.5 |
| cka | step_size=0.2,tolerance=0.01 | 2.57e-02 | +0.4 ± 2.1 | -1.2 ± 1.0 | -0.1 ± 2.1 | -2.0 ± 1.1 | 0.047 / 0.048 | 0.325 | 12.3 |
| duplicate | default | 0.00e+00 | +1.4 ± 0.9 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 6.73e-02 | +1.6 ± 1.2 | +0.0 ± 0.0 | +1.9 ± 1.4 | +0.0 ± 0.0 | 0.004 / 0.006 | 0.961 | 3.3 |
| logdet | step_size=0.1,tolerance=0.0001 | 3.03e-04 | +1.4 ± 1.0 | -0.1 ± 0.5 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 0.979 | 18.2 |
| logdet | step_size=0.1,tolerance=0.001 | 2.89e-03 | +1.4 ± 1.0 | -0.1 ± 0.6 | +1.7 ± 1.0 | -0.2 ± 0.5 | 0.003 / 0.002 | 0.917 | 17.5 |
| logdet | step_size=0.1,tolerance=0.01 | 2.12e-02 | +1.4 ± 0.9 | -0.1 ± 0.5 | +1.6 ± 1.2 | -0.3 ± 0.4 | 0.031 / 0.023 | 0.807 | 9.5 |
| logdet | step_size=0.2,tolerance=0.0001 | 3.09e-04 | +1.4 ± 1.1 | -0.1 ± 0.5 | +1.7 ± 0.9 | -0.1 ± 0.8 | 0.000 / 0.000 | 0.978 | 23.2 |
| logdet | step_size=0.2,tolerance=0.001 | 2.95e-03 | +1.4 ± 1.0 | -0.1 ± 0.6 | +1.7 ± 1.0 | -0.2 ± 0.5 | 0.003 / 0.003 | 0.910 | 20.6 |
| logdet | step_size=0.2,tolerance=0.01 | 3.06e-02 | +1.5 ± 1.2 | -0.0 ± 0.4 | +1.7 ± 1.4 | -0.2 ± 0.2 | 0.054 / 0.040 | 0.773 | 17.3 |
| perturb_restore | step_size=0.1,tolerance=0.0001 | 1.92e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 3.5 |
| perturb_restore | step_size=0.1,tolerance=0.001 | 1.92e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 3.6 |
| perturb_restore | step_size=0.1,tolerance=0.01 | 1.92e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 3.2 |
| perturb_restore | step_size=0.2,tolerance=0.0001 | 3.20e-04 | +1.4 ± 1.0 | -0.1 ± 0.6 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 5.6 |
| perturb_restore | step_size=0.2,tolerance=0.001 | 7.62e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 3.6 |
| perturb_restore | step_size=0.2,tolerance=0.01 | 7.62e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 3.7 |
| random | step_size=0.1,tolerance=0.0001 | 1.27e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 6.9 |
| random | step_size=0.1,tolerance=0.001 | 1.27e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 8.1 |
| random | step_size=0.1,tolerance=0.01 | 1.27e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 8.2 |
| random | step_size=0.2,tolerance=0.0001 | 4.48e-04 | +1.4 ± 0.9 | -0.2 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 8.1 |
| random | step_size=0.2,tolerance=0.001 | 5.12e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 7.9 |
| random | step_size=0.2,tolerance=0.01 | 5.12e-04 | +1.4 ± 1.0 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.000 / 0.000 | 1.000 | 8.8 |
| residual | step_size=0.1,tolerance=0.0001 | 2.73e-04 | +1.4 ± 0.9 | -0.2 ± 0.8 | +1.7 ± 0.8 | -0.2 ± 0.8 | 0.001 / 0.000 | 1.000 | 37.2 |
| residual | step_size=0.1,tolerance=0.001 | 2.77e-03 | +1.3 ± 1.0 | -0.2 ± 0.8 | +1.7 ± 0.8 | -0.2 ± 1.0 | 0.008 / 0.004 | 0.980 | 39.5 |
| residual | step_size=0.1,tolerance=0.01 | 1.54e-02 | +1.2 ± 1.1 | -0.3 ± 1.0 | +1.2 ± 1.4 | -0.6 ± 1.1 | 0.257 / 0.145 | 0.403 | 8.0 |
| residual | step_size=0.2,tolerance=0.0001 | 2.89e-04 | +1.4 ± 1.0 | -0.2 ± 0.8 | +1.7 ± 0.9 | -0.2 ± 0.8 | 0.001 / 0.000 | 1.000 | 43.2 |
| residual | step_size=0.2,tolerance=0.001 | 2.95e-03 | +1.4 ± 0.9 | -0.1 ± 0.7 | +1.7 ± 0.9 | -0.1 ± 1.0 | 0.007 / 0.004 | 0.985 | 41.1 |
| residual | step_size=0.2,tolerance=0.01 | 2.52e-02 | +0.5 ± 0.8 | -1.1 ± 1.1 | +0.1 ± 1.0 | -1.7 ± 1.1 | 0.715 / 0.440 | 0.121 | 9.6 |

### synthetic, members=2

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 2.68e-04 | +0.1 ± 0.2 | -1.6 ± 0.7 | -0.1 ± 0.4 | -0.3 ± 0.5 | 0.001 / 0.001 | 0.684 | 9.8 |
| cka | step_size=0.1,tolerance=0.001 | 2.30e-03 | +0.2 ± 0.6 | -1.4 ± 0.8 | -0.4 ± 0.7 | -0.7 ± 0.8 | 0.012 / 0.013 | 0.501 | 6.6 |
| cka | step_size=0.1,tolerance=0.01 | 6.67e-03 | +0.2 ± 0.9 | -1.4 ± 1.1 | -0.6 ± 1.2 | -0.9 ± 1.6 | 0.047 / 0.053 | 0.409 | 4.6 |
| cka | step_size=0.2,tolerance=0.0001 | 2.71e-04 | +0.0 ± 0.2 | -1.6 ± 0.6 | -0.1 ± 0.3 | -0.3 ± 0.5 | 0.001 / 0.001 | 0.686 | 11.7 |
| cka | step_size=0.2,tolerance=0.001 | 2.31e-03 | +0.2 ± 0.6 | -1.5 ± 0.9 | -0.4 ± 0.6 | -0.7 ± 0.8 | 0.013 / 0.015 | 0.485 | 9.7 |
| cka | step_size=0.2,tolerance=0.01 | 1.92e-02 | +0.5 ± 0.8 | -1.1 ± 1.0 | -1.5 ± 0.9 | -1.8 ± 1.1 | 0.175 / 0.190 | 0.118 | 5.1 |
| duplicate | default | 0.00e+00 | -0.0 ± 0.2 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.4 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 9.72e-02 | +1.6 ± 0.6 | +0.0 ± 0.0 | +0.3 ± 0.6 | +0.0 ± 0.0 | 0.058 / 0.062 | 0.889 | 1.5 |
| logdet | step_size=0.1,tolerance=0.0001 | 1.90e-04 | +0.2 ± 0.4 | -1.5 ± 0.9 | -0.5 ± 0.4 | -0.8 ± 0.6 | 0.001 / 0.001 | 0.994 | 19.4 |
| logdet | step_size=0.1,tolerance=0.001 | 1.89e-03 | +1.3 ± 0.8 | -0.4 ± 1.1 | -0.4 ± 0.2 | -0.7 ± 0.6 | 0.008 / 0.006 | 0.978 | 21.3 |
| logdet | step_size=0.1,tolerance=0.01 | 1.64e-02 | +4.9 ± 1.6 | +3.2 ± 1.7 | +0.0 ± 0.4 | -0.2 ± 0.7 | 0.094 / 0.069 | 0.848 | 5.2 |
| logdet | step_size=0.2,tolerance=0.0001 | 1.99e-04 | +0.2 ± 0.3 | -1.5 ± 0.8 | -0.5 ± 0.4 | -0.8 ± 0.5 | 0.001 / 0.001 | 0.994 | 20.6 |
| logdet | step_size=0.2,tolerance=0.001 | 1.90e-03 | +1.3 ± 0.9 | -0.3 ± 1.1 | -0.5 ± 0.3 | -0.7 ± 0.6 | 0.007 / 0.006 | 0.978 | 24.9 |
| logdet | step_size=0.2,tolerance=0.01 | 1.93e-02 | +5.2 ± 1.6 | +3.5 ± 1.7 | +0.3 ± 0.6 | +0.1 ± 0.8 | 0.094 / 0.070 | 0.854 | 22.2 |
| perturb_restore | step_size=0.1,tolerance=0.0001 | 1.64e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.5 | 0.000 / 0.000 | 0.999 | 1.4 |
| perturb_restore | step_size=0.1,tolerance=0.001 | 1.64e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.5 | 0.000 / 0.000 | 0.999 | 1.9 |
| perturb_restore | step_size=0.1,tolerance=0.01 | 1.64e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.5 | 0.000 / 0.000 | 0.999 | 1.8 |
| perturb_restore | step_size=0.2,tolerance=0.0001 | 2.05e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.5 | 0.000 / 0.000 | 0.999 | 3.4 |
| perturb_restore | step_size=0.2,tolerance=0.001 | 6.69e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.5 ± 0.5 | 0.001 / 0.001 | 0.998 | 1.7 |
| perturb_restore | step_size=0.2,tolerance=0.01 | 6.69e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.5 ± 0.5 | 0.001 / 0.001 | 0.998 | 1.7 |
| random | step_size=0.1,tolerance=0.0001 | 1.05e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.5 | 0.000 / 0.000 | 0.999 | 4.5 |
| random | step_size=0.1,tolerance=0.001 | 1.05e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.5 | 0.000 / 0.000 | 0.999 | 4.6 |
| random | step_size=0.1,tolerance=0.01 | 1.05e-04 | +0.0 ± 0.3 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.5 | 0.000 / 0.000 | 0.999 | 4.4 |
| random | step_size=0.2,tolerance=0.0001 | 2.63e-04 | -0.0 ± 0.2 | -1.6 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.4 | 0.001 / 0.001 | 0.999 | 5.4 |
| random | step_size=0.2,tolerance=0.001 | 4.24e-04 | +0.0 ± 0.3 | -1.6 ± 0.9 | -0.3 ± 0.2 | -0.5 ± 0.5 | 0.001 / 0.001 | 0.998 | 5.0 |
| random | step_size=0.2,tolerance=0.01 | 4.24e-04 | +0.0 ± 0.3 | -1.6 ± 0.9 | -0.3 ± 0.2 | -0.5 ± 0.5 | 0.001 / 0.001 | 0.998 | 4.5 |
| residual | step_size=0.1,tolerance=0.0001 | 1.92e-04 | +0.2 ± 0.3 | -1.5 ± 0.8 | -0.3 ± 0.2 | -0.6 ± 0.4 | 0.001 / 0.001 | 0.999 | 20.8 |
| residual | step_size=0.1,tolerance=0.001 | 1.88e-03 | +1.3 ± 1.0 | -0.3 ± 1.2 | -0.3 ± 0.4 | -0.6 ± 0.3 | 0.019 / 0.013 | 0.974 | 17.7 |
| residual | step_size=0.1,tolerance=0.01 | 1.04e-02 | +1.0 ± 0.5 | -0.6 ± 0.8 | -1.0 ± 0.6 | -1.3 ± 1.0 | 0.618 / 0.522 | 0.181 | 4.5 |
| residual | step_size=0.2,tolerance=0.0001 | 1.98e-04 | +0.2 ± 0.3 | -1.4 ± 0.8 | -0.3 ± 0.3 | -0.6 ± 0.4 | 0.001 / 0.001 | 0.999 | 22.5 |
| residual | step_size=0.2,tolerance=0.001 | 1.89e-03 | +1.2 ± 0.5 | -0.4 ± 0.9 | -0.3 ± 0.5 | -0.5 ± 0.1 | 0.015 / 0.011 | 0.981 | 26.8 |
| residual | step_size=0.2,tolerance=0.01 | 2.01e-02 | +1.2 ± 1.0 | -0.4 ± 1.1 | -1.2 ± 0.5 | -1.5 ± 0.8 | 0.957 / 0.863 | 0.029 | 5.6 |

### synthetic, members=4

| method | config | held-out teacher MSE | gain vs anchor (full) | vs independent (full) | gain vs anchor (l64) | vs independent (l64) | novelty in / out | CKA to anchor | wall s |
|---|---|---|---|---|---|---|---|
| cka | step_size=0.1,tolerance=0.0001 | 2.70e-04 | +0.2 ± 0.4 | -3.4 ± 0.6 | -0.5 ± 0.3 | -0.8 ± 0.5 | 0.001 / 0.001 | 0.666 | 19.1 |
| cka | step_size=0.1,tolerance=0.001 | 2.40e-03 | +0.6 ± 0.8 | -3.0 ± 0.7 | +0.4 ± 0.4 | +0.0 ± 0.6 | 0.010 / 0.011 | 0.471 | 13.6 |
| cka | step_size=0.1,tolerance=0.01 | 6.90e-03 | +1.4 ± 1.3 | -2.1 ± 1.4 | +0.6 ± 0.8 | +0.2 ± 1.0 | 0.041 / 0.046 | 0.412 | 9.3 |
| cka | step_size=0.2,tolerance=0.0001 | 2.74e-04 | +0.2 ± 0.4 | -3.4 ± 0.6 | -0.5 ± 0.3 | -0.8 ± 0.5 | 0.001 / 0.001 | 0.667 | 25.3 |
| cka | step_size=0.2,tolerance=0.001 | 2.43e-03 | +0.7 ± 0.9 | -2.9 ± 0.7 | +0.4 ± 0.4 | +0.0 ± 0.6 | 0.012 / 0.013 | 0.466 | 19.3 |
| cka | step_size=0.2,tolerance=0.01 | 2.01e-02 | +1.2 ± 1.8 | -2.4 ± 1.4 | -1.6 ± 0.7 | -1.9 ± 1.0 | 0.137 / 0.154 | 0.185 | 12.2 |
| duplicate | default | 0.00e+00 | +0.0 ± 0.3 | -3.6 ± 0.8 | -0.7 ± 0.4 | -1.1 ± 0.4 | 0.000 / 0.000 | 1.000 | 0.0 |
| independent | default | 9.58e-02 | +3.6 ± 0.7 | +0.0 ± 0.0 | +0.3 ± 0.6 | +0.0 ± 0.0 | 0.042 / 0.046 | 0.886 | 3.0 |
| logdet | step_size=0.1,tolerance=0.0001 | 1.88e-04 | +0.3 ± 0.4 | -3.2 ± 0.6 | -0.8 ± 0.4 | -1.2 ± 0.3 | 0.001 / 0.001 | 0.995 | 44.0 |
| logdet | step_size=0.1,tolerance=0.001 | 1.91e-03 | +2.9 ± 1.0 | -0.7 ± 1.0 | -0.6 ± 0.4 | -1.0 ± 0.3 | 0.006 / 0.005 | 0.980 | 47.9 |
| logdet | step_size=0.1,tolerance=0.01 | 1.69e-02 | +6.4 ± 1.2 | +2.9 ± 1.0 | +0.2 ± 0.4 | -0.1 ± 0.5 | 0.067 / 0.054 | 0.854 | 10.7 |
| logdet | step_size=0.2,tolerance=0.0001 | 1.97e-04 | +0.4 ± 0.3 | -3.2 ± 0.5 | -0.9 ± 0.4 | -1.2 ± 0.3 | 0.001 / 0.001 | 0.994 | 42.1 |
| logdet | step_size=0.2,tolerance=0.001 | 1.90e-03 | +2.7 ± 0.8 | -0.9 ± 0.6 | -0.6 ± 0.4 | -0.9 ± 0.3 | 0.006 / 0.005 | 0.979 | 48.0 |
| logdet | step_size=0.2,tolerance=0.01 | 2.00e-02 | +6.7 ± 1.3 | +3.1 ± 1.2 | +0.3 ± 0.6 | -0.0 ± 0.3 | 0.069 / 0.056 | 0.856 | 44.2 |
| perturb_restore | step_size=0.1,tolerance=0.0001 | 1.66e-04 | +0.1 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.0 ± 0.4 | 0.000 / 0.000 | 0.999 | 2.9 |
| perturb_restore | step_size=0.1,tolerance=0.001 | 1.66e-04 | +0.1 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.0 ± 0.4 | 0.000 / 0.000 | 0.999 | 3.9 |
| perturb_restore | step_size=0.1,tolerance=0.01 | 1.66e-04 | +0.1 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.0 ± 0.4 | 0.000 / 0.000 | 0.999 | 3.5 |
| perturb_restore | step_size=0.2,tolerance=0.0001 | 2.06e-04 | +0.1 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.1 ± 0.4 | 0.000 / 0.000 | 0.999 | 6.5 |
| perturb_restore | step_size=0.2,tolerance=0.001 | 6.71e-04 | +0.1 ± 0.3 | -3.4 ± 0.8 | -0.7 ± 0.3 | -1.1 ± 0.4 | 0.001 / 0.001 | 0.998 | 3.2 |
| perturb_restore | step_size=0.2,tolerance=0.01 | 6.71e-04 | +0.1 ± 0.3 | -3.4 ± 0.8 | -0.7 ± 0.3 | -1.1 ± 0.4 | 0.001 / 0.001 | 0.998 | 3.5 |
| random | step_size=0.1,tolerance=0.0001 | 1.07e-04 | +0.0 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.1 ± 0.4 | 0.000 / 0.000 | 0.999 | 9.0 |
| random | step_size=0.1,tolerance=0.001 | 1.07e-04 | +0.0 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.1 ± 0.4 | 0.000 / 0.000 | 0.999 | 9.2 |
| random | step_size=0.1,tolerance=0.01 | 1.07e-04 | +0.0 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.1 ± 0.4 | 0.000 / 0.000 | 0.999 | 8.8 |
| random | step_size=0.2,tolerance=0.0001 | 2.65e-04 | +0.0 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.1 ± 0.4 | 0.001 / 0.001 | 0.999 | 10.7 |
| random | step_size=0.2,tolerance=0.001 | 4.29e-04 | +0.1 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.0 ± 0.4 | 0.001 / 0.001 | 0.998 | 10.1 |
| random | step_size=0.2,tolerance=0.01 | 4.29e-04 | +0.1 ± 0.3 | -3.5 ± 0.8 | -0.7 ± 0.3 | -1.0 ± 0.4 | 0.001 / 0.001 | 0.998 | 9.5 |
| residual | step_size=0.1,tolerance=0.0001 | 1.94e-04 | +0.3 ± 0.3 | -3.3 ± 0.7 | -0.7 ± 0.4 | -1.0 ± 0.4 | 0.001 / 0.001 | 0.999 | 41.2 |
| residual | step_size=0.1,tolerance=0.001 | 1.95e-03 | +1.9 ± 1.0 | -1.6 ± 1.0 | -0.6 ± 0.5 | -0.9 ± 0.3 | 0.014 / 0.010 | 0.982 | 43.4 |
| residual | step_size=0.1,tolerance=0.01 | 1.04e-02 | +3.7 ± 2.3 | +0.1 ± 1.8 | +0.0 ± 1.7 | -0.3 ± 2.2 | 0.464 / 0.386 | 0.259 | 8.9 |
| residual | step_size=0.2,tolerance=0.0001 | 1.99e-04 | +0.3 ± 0.2 | -3.3 ± 0.7 | -0.7 ± 0.4 | -1.1 ± 0.3 | 0.001 / 0.001 | 0.999 | 50.6 |
| residual | step_size=0.2,tolerance=0.001 | 1.96e-03 | +1.8 ± 0.4 | -1.8 ± 0.6 | -0.6 ± 0.7 | -0.9 ± 0.3 | 0.012 / 0.008 | 0.986 | 55.1 |
| residual | step_size=0.2,tolerance=0.01 | 2.04e-02 | +3.8 ± 1.7 | +0.3 ± 1.9 | -0.3 ± 2.1 | -0.6 ± 2.4 | 0.915 / 0.796 | 0.035 | 11.2 |

### Paired method differences (accuracy points, config-averaged per seed, 95% CI over seeds)

| comparison | dataset | members | labels | difference |
|---|---|---|---|---|
| cka-random | breast-cancer | 2 | full | -0.47 ± 0.24 |
| cka-random | breast-cancer | 2 | l64 | -0.58 ± 0.61 |
| cka-random | breast-cancer | 4 | full | -0.24 ± 0.21 |
| cka-random | breast-cancer | 4 | l64 | -0.61 ± 0.29 |
| cka-random | synthetic | 2 | full | +0.19 ± 0.43 |
| cka-random | synthetic | 2 | l64 | -0.21 ± 0.40 |
| cka-random | synthetic | 4 | full | +0.68 ± 0.74 |
| cka-random | synthetic | 4 | l64 | +0.50 ± 0.41 |
| independent-duplicate | breast-cancer | 2 | full | +0.16 ± 0.79 |
| independent-duplicate | breast-cancer | 2 | l64 | +0.05 ± 0.86 |
| independent-duplicate | breast-cancer | 4 | full | +0.12 ± 0.71 |
| independent-duplicate | breast-cancer | 4 | l64 | +0.19 ± 0.77 |
| independent-duplicate | synthetic | 2 | full | +1.64 ± 0.78 |
| independent-duplicate | synthetic | 2 | l64 | +0.59 ± 0.36 |
| independent-duplicate | synthetic | 4 | full | +3.58 ± 0.81 |
| independent-duplicate | synthetic | 4 | l64 | +1.06 ± 0.36 |
| logdet-cka | breast-cancer | 2 | full | +0.51 ± 0.38 |
| logdet-cka | breast-cancer | 2 | l64 | +0.66 ± 0.76 |
| logdet-cka | breast-cancer | 4 | full | +0.27 ± 0.42 |
| logdet-cka | breast-cancer | 4 | l64 | +0.59 ± 0.49 |
| logdet-cka | synthetic | 2 | full | +1.96 ± 0.47 |
| logdet-cka | synthetic | 2 | l64 | +0.24 ± 0.17 |
| logdet-cka | synthetic | 4 | full | +2.50 ± 0.19 |
| logdet-cka | synthetic | 4 | l64 | -0.19 ± 0.38 |
| logdet-random | breast-cancer | 2 | full | +0.05 ± 0.22 |
| logdet-random | breast-cancer | 2 | l64 | +0.08 ± 0.38 |
| logdet-random | breast-cancer | 4 | full | +0.03 ± 0.38 |
| logdet-random | breast-cancer | 4 | l64 | -0.02 ± 0.34 |
| logdet-random | synthetic | 2 | full | +2.15 ± 0.78 |
| logdet-random | synthetic | 2 | l64 | +0.04 ± 0.28 |
| logdet-random | synthetic | 4 | full | +3.18 ± 0.68 |
| logdet-random | synthetic | 4 | l64 | +0.31 ± 0.19 |
| random-duplicate | breast-cancer | 2 | full | -0.01 ± 0.03 |
| random-duplicate | breast-cancer | 2 | l64 | -0.00 ± 0.10 |
| random-duplicate | breast-cancer | 4 | full | -0.03 ± 0.06 |
| random-duplicate | breast-cancer | 4 | l64 | +0.01 ± 0.03 |
| random-duplicate | synthetic | 2 | full | +0.03 ± 0.11 |
| random-duplicate | synthetic | 2 | l64 | +0.03 ± 0.13 |
| random-duplicate | synthetic | 4 | full | +0.05 ± 0.07 |
| random-duplicate | synthetic | 4 | l64 | +0.01 ± 0.17 |
| random-perturb_restore | breast-cancer | 2 | full | +0.00 ± 0.00 |
| random-perturb_restore | breast-cancer | 2 | l64 | +0.01 ± 0.02 |
| random-perturb_restore | breast-cancer | 4 | full | -0.00 ± 0.01 |
| random-perturb_restore | breast-cancer | 4 | l64 | +0.00 ± 0.00 |
| random-perturb_restore | synthetic | 2 | full | -0.01 ± 0.01 |
| random-perturb_restore | synthetic | 2 | l64 | -0.01 ± 0.03 |
| random-perturb_restore | synthetic | 4 | full | -0.04 ± 0.04 |
| random-perturb_restore | synthetic | 4 | l64 | +0.00 ± 0.02 |
| residual-cka | breast-cancer | 2 | full | +0.20 ± 0.22 |
| residual-cka | breast-cancer | 2 | l64 | +0.31 ± 0.44 |
| residual-cka | breast-cancer | 4 | full | +0.03 ± 0.26 |
| residual-cka | breast-cancer | 4 | l64 | +0.28 ± 0.33 |
| residual-cka | synthetic | 2 | full | +0.65 ± 0.56 |
| residual-cka | synthetic | 2 | l64 | -0.07 ± 0.40 |
| residual-cka | synthetic | 4 | full | +1.24 ± 0.82 |
| residual-cka | synthetic | 4 | l64 | -0.27 ± 0.62 |
| residual-duplicate | breast-cancer | 2 | full | -0.28 ± 0.11 |
| residual-duplicate | breast-cancer | 2 | l64 | -0.27 ± 0.21 |
| residual-duplicate | breast-cancer | 4 | full | -0.23 ± 0.16 |
| residual-duplicate | breast-cancer | 4 | l64 | -0.32 ± 0.19 |
| residual-duplicate | synthetic | 2 | full | +0.87 ± 0.34 |
| residual-duplicate | synthetic | 2 | l64 | -0.25 ± 0.15 |
| residual-duplicate | synthetic | 4 | full | +1.98 ± 0.58 |
| residual-duplicate | synthetic | 4 | l64 | +0.24 ± 0.44 |
| residual-logdet | breast-cancer | 2 | full | -0.31 ± 0.27 |
| residual-logdet | breast-cancer | 2 | l64 | -0.35 ± 0.38 |
| residual-logdet | breast-cancer | 4 | full | -0.24 ± 0.40 |
| residual-logdet | breast-cancer | 4 | l64 | -0.31 ± 0.41 |
| residual-logdet | synthetic | 2 | full | -1.31 ± 0.77 |
| residual-logdet | synthetic | 2 | l64 | -0.32 ± 0.29 |
| residual-logdet | synthetic | 4 | full | -1.26 ± 0.71 |
| residual-logdet | synthetic | 4 | l64 | -0.08 ± 0.58 |
| residual-random | breast-cancer | 2 | full | -0.26 ± 0.09 |
| residual-random | breast-cancer | 2 | l64 | -0.27 ± 0.19 |
| residual-random | breast-cancer | 4 | full | -0.21 ± 0.18 |
| residual-random | breast-cancer | 4 | l64 | -0.33 ± 0.17 |
| residual-random | synthetic | 2 | full | +0.84 ± 0.32 |
| residual-random | synthetic | 2 | l64 | -0.28 ± 0.11 |
| residual-random | synthetic | 4 | full | +1.93 ± 0.55 |
| residual-random | synthetic | 4 | l64 | +0.23 ± 0.40 |

### Best mean gain over anchor within a held-out drift budget (descriptive, config chosen on the same seeds)

| dataset | members | labels | method | MSE <= 1e-4 | MSE <= 0.001 | MSE <= 0.01 | MSE <= 0.1 |
|---|---|---|---|---|---|---|---|
| breast-cancer | 2 | full | cka | - | +1.2 ± 0.8 | +1.2 ± 0.8 | +1.2 ± 0.8 |
| breast-cancer | 2 | l64 | cka | - | +1.1 ± 0.9 | +1.1 ± 0.9 | +1.1 ± 0.9 |
| breast-cancer | 2 | full | duplicate | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 |
| breast-cancer | 2 | l64 | duplicate | +1.1 ± 0.4 | +1.1 ± 0.4 | +1.1 ± 0.4 | +1.1 ± 0.4 |
| breast-cancer | 2 | full | independent | - | - | - | +1.3 ± 1.1 |
| breast-cancer | 2 | l64 | independent | - | - | - | +1.2 ± 1.2 |
| breast-cancer | 2 | full | logdet | - | +1.0 ± 0.8 | +1.2 ± 0.9 | +1.3 ± 1.1 |
| breast-cancer | 2 | l64 | logdet | - | +1.1 ± 0.5 | +1.2 ± 0.7 | +1.3 ± 1.1 |
| breast-cancer | 2 | full | perturb_restore | - | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 |
| breast-cancer | 2 | l64 | perturb_restore | - | +1.1 ± 0.5 | +1.1 ± 0.5 | +1.1 ± 0.5 |
| breast-cancer | 2 | full | random | - | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 |
| breast-cancer | 2 | l64 | random | - | +1.1 ± 0.5 | +1.1 ± 0.5 | +1.1 ± 0.5 |
| breast-cancer | 2 | full | residual | - | +1.1 ± 0.7 | +1.1 ± 0.7 | +1.1 ± 0.7 |
| breast-cancer | 2 | l64 | residual | - | +1.1 ± 0.5 | +1.1 ± 0.5 | +1.1 ± 0.5 |
| breast-cancer | 4 | full | cka | - | +1.4 ± 0.9 | +1.4 ± 0.6 | +1.4 ± 0.6 |
| breast-cancer | 4 | l64 | cka | - | +1.5 ± 0.8 | +1.5 ± 0.8 | +1.5 ± 0.8 |
| breast-cancer | 4 | full | duplicate | +1.4 ± 0.9 | +1.4 ± 0.9 | +1.4 ± 0.9 | +1.4 ± 0.9 |
| breast-cancer | 4 | l64 | duplicate | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 |
| breast-cancer | 4 | full | independent | - | - | - | +1.6 ± 1.2 |
| breast-cancer | 4 | l64 | independent | - | - | - | +1.9 ± 1.4 |
| breast-cancer | 4 | full | logdet | - | +1.4 ± 1.1 | +1.4 ± 1.0 | +1.5 ± 1.2 |
| breast-cancer | 4 | l64 | logdet | - | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 |
| breast-cancer | 4 | full | perturb_restore | - | +1.4 ± 1.0 | +1.4 ± 1.0 | +1.4 ± 1.0 |
| breast-cancer | 4 | l64 | perturb_restore | - | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 |
| breast-cancer | 4 | full | random | - | +1.4 ± 1.0 | +1.4 ± 1.0 | +1.4 ± 1.0 |
| breast-cancer | 4 | l64 | random | - | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 |
| breast-cancer | 4 | full | residual | - | +1.4 ± 1.0 | +1.4 ± 0.9 | +1.4 ± 0.9 |
| breast-cancer | 4 | l64 | residual | - | +1.7 ± 0.9 | +1.7 ± 0.9 | +1.7 ± 0.9 |
| synthetic | 2 | full | cka | - | +0.1 ± 0.2 | +0.2 ± 0.9 | +0.5 ± 0.8 |
| synthetic | 2 | l64 | cka | - | -0.1 ± 0.3 | -0.1 ± 0.3 | -0.1 ± 0.3 |
| synthetic | 2 | full | duplicate | -0.0 ± 0.2 | -0.0 ± 0.2 | -0.0 ± 0.2 | -0.0 ± 0.2 |
| synthetic | 2 | l64 | duplicate | -0.3 ± 0.2 | -0.3 ± 0.2 | -0.3 ± 0.2 | -0.3 ± 0.2 |
| synthetic | 2 | full | independent | - | - | - | +1.6 ± 0.6 |
| synthetic | 2 | l64 | independent | - | - | - | +0.3 ± 0.6 |
| synthetic | 2 | full | logdet | - | +0.2 ± 0.4 | +1.3 ± 0.9 | +5.2 ± 1.6 |
| synthetic | 2 | l64 | logdet | - | -0.5 ± 0.4 | -0.4 ± 0.2 | +0.3 ± 0.6 |
| synthetic | 2 | full | perturb_restore | - | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 |
| synthetic | 2 | l64 | perturb_restore | - | -0.3 ± 0.2 | -0.3 ± 0.2 | -0.3 ± 0.2 |
| synthetic | 2 | full | random | - | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 |
| synthetic | 2 | l64 | random | - | -0.3 ± 0.2 | -0.3 ± 0.2 | -0.3 ± 0.2 |
| synthetic | 2 | full | residual | - | +0.2 ± 0.3 | +1.3 ± 1.0 | +1.3 ± 1.0 |
| synthetic | 2 | l64 | residual | - | -0.3 ± 0.3 | -0.3 ± 0.5 | -0.3 ± 0.5 |
| synthetic | 4 | full | cka | - | +0.2 ± 0.4 | +1.4 ± 1.3 | +1.4 ± 1.3 |
| synthetic | 4 | l64 | cka | - | -0.5 ± 0.3 | +0.6 ± 0.8 | +0.6 ± 0.8 |
| synthetic | 4 | full | duplicate | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 | +0.0 ± 0.3 |
| synthetic | 4 | l64 | duplicate | -0.7 ± 0.4 | -0.7 ± 0.4 | -0.7 ± 0.4 | -0.7 ± 0.4 |
| synthetic | 4 | full | independent | - | - | - | +3.6 ± 0.7 |
| synthetic | 4 | l64 | independent | - | - | - | +0.3 ± 0.6 |
| synthetic | 4 | full | logdet | - | +0.4 ± 0.3 | +2.9 ± 1.0 | +6.7 ± 1.3 |
| synthetic | 4 | l64 | logdet | - | -0.8 ± 0.4 | -0.6 ± 0.4 | +0.3 ± 0.6 |
| synthetic | 4 | full | perturb_restore | - | +0.1 ± 0.3 | +0.1 ± 0.3 | +0.1 ± 0.3 |
| synthetic | 4 | l64 | perturb_restore | - | -0.7 ± 0.3 | -0.7 ± 0.3 | -0.7 ± 0.3 |
| synthetic | 4 | full | random | - | +0.1 ± 0.3 | +0.1 ± 0.3 | +0.1 ± 0.3 |
| synthetic | 4 | l64 | random | - | -0.7 ± 0.3 | -0.7 ± 0.3 | -0.7 ± 0.3 |
| synthetic | 4 | full | residual | - | +0.3 ± 0.2 | +1.9 ± 1.0 | +3.8 ± 1.7 |
| synthetic | 4 | l64 | residual | - | -0.7 ± 0.4 | -0.6 ± 0.5 | +0.0 ± 1.7 |

### Paired differences per config (accuracy points, 95% CI over seeds)

| comparison | dataset | members | labels | config | difference |
|---|---|---|---|---|---|
| logdet-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.16 ± 0.32 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | +0.51 ± 0.70 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | +1.28 ± 1.12 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.21 ± 0.36 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.51 ± 0.78 |
| logdet-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +1.14 ± 0.76 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | +0.09 ± 0.64 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.65 ± 0.86 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +1.23 ± 1.63 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.05 ± 0.68 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.51 ± 1.01 |
| logdet-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +1.42 ± 0.47 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | +0.05 ± 0.46 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | +0.00 ± 0.49 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | +0.37 ± 1.01 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.05 ± 0.45 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | +0.00 ± 0.54 |
| logdet-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | +1.16 ± 1.12 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.19 ± 0.44 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.47 ± 0.63 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.53 ± 1.21 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | +0.19 ± 0.36 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.33 ± 0.51 |
| logdet-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | +1.84 ± 1.30 |
| logdet-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.09 ± 0.19 |
| logdet-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +1.09 ± 0.55 |
| logdet-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +4.63 ± 1.06 |
| logdet-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.12 ± 0.19 |
| logdet-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.18 ± 0.67 |
| logdet-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +4.67 ± 1.01 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.44 ± 0.36 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.00 ± 0.55 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.65 ± 1.00 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.46 ± 0.34 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.08 ± 0.49 |
| logdet-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | +1.80 ± 0.61 |
| logdet-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.14 ± 0.25 |
| logdet-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +2.27 ± 0.48 |
| logdet-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +4.99 ± 1.26 |
| logdet-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.17 ± 0.15 |
| logdet-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +1.96 ± 0.11 |
| logdet-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +5.47 ± 0.78 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.36 ± 0.31 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.99 ± 0.49 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.33 ± 0.76 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.40 ± 0.28 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.95 ± 0.41 |
| logdet-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | +1.91 ± 0.78 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.28 ± 0.96 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.07 ± 0.84 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.02 ± 0.31 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.26 ± 0.99 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | -0.09 ± 0.90 |
| logdet-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | -0.05 ± 0.19 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.05 ± 0.91 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.02 ± 0.67 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.12 ± 0.43 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.05 ± 0.91 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.02 ± 0.75 |
| logdet-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.19 ± 0.30 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.14 ± 0.52 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.12 ± 0.62 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.12 ± 0.54 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | -0.12 ± 0.54 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | -0.14 ± 0.57 |
| logdet-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -0.02 ± 0.41 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.16 ± 0.76 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.19 ± 0.47 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.30 ± 0.42 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.14 ± 0.80 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.21 ± 0.47 |
| logdet-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.16 ± 0.24 |
| logdet-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | -1.46 ± 0.85 |
| logdet-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | -0.36 ± 1.14 |
| logdet-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +3.25 ± 1.68 |
| logdet-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | -1.47 ± 0.79 |
| logdet-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | -0.28 ± 1.14 |
| logdet-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +3.54 ± 1.70 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.76 ± 0.55 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.66 ± 0.59 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.25 ± 0.67 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.78 ± 0.53 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.73 ± 0.64 |
| logdet-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.05 ± 0.82 |
| logdet-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | -3.24 ± 0.57 |
| logdet-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | -0.69 ± 0.97 |
| logdet-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +2.85 ± 0.99 |
| logdet-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | -3.22 ± 0.52 |
| logdet-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | -0.91 ± 0.61 |
| logdet-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +3.12 ± 1.15 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -1.20 ± 0.27 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.98 ± 0.28 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.11 ± 0.47 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -1.21 ± 0.25 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.93 ± 0.30 |
| logdet-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.00 ± 0.32 |
| logdet-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.12 ± 0.18 |
| logdet-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | +0.09 ± 0.21 |
| logdet-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | +0.14 ± 0.64 |
| logdet-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.07 ± 0.16 |
| logdet-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.09 ± 0.21 |
| logdet-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +0.14 ± 0.80 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | +0.02 ± 0.16 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.09 ± 0.37 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.19 ± 0.77 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.06 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.00 ± 0.31 |
| logdet-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.21 ± 0.91 |
| logdet-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | +0.00 ± 0.27 |
| logdet-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | +0.02 ± 0.24 |
| logdet-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | +0.02 ± 0.57 |
| logdet-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.05 ± 0.22 |
| logdet-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | +0.00 ± 0.23 |
| logdet-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | +0.12 ± 0.90 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.02 ± 0.06 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.00 ± 0.34 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.12 ± 0.62 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | +0.02 ± 0.06 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.05 ± 0.36 |
| logdet-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.00 ± 0.78 |
| logdet-random | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.14 ± 0.24 |
| logdet-random | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +1.25 ± 0.76 |
| logdet-random | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +4.85 ± 1.52 |
| logdet-random | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.17 ± 0.22 |
| logdet-random | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.32 ± 0.76 |
| logdet-random | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +5.15 ± 1.54 |
| logdet-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.18 ± 0.25 |
| logdet-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.08 ± 0.22 |
| logdet-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.33 ± 0.37 |
| logdet-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.22 ± 0.24 |
| logdet-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.21 ± 0.23 |
| logdet-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.57 ± 0.56 |
| logdet-random | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.31 ± 0.28 |
| logdet-random | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +2.86 ± 0.90 |
| logdet-random | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +6.40 ± 1.05 |
| logdet-random | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.32 ± 0.29 |
| logdet-random | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +2.59 ± 0.80 |
| logdet-random | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +6.62 ± 1.14 |
| logdet-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.14 ± 0.13 |
| logdet-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.08 ± 0.17 |
| logdet-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.95 ± 0.37 |
| logdet-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.16 ± 0.18 |
| logdet-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.10 ± 0.10 |
| logdet-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | +1.03 ± 0.40 |
| residual-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.07 ± 0.38 |
| residual-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | +0.26 ± 0.84 |
| residual-cka | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | +0.63 ± 0.56 |
| residual-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.16 ± 0.39 |
| residual-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | +0.26 ± 0.83 |
| residual-cka | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | +0.30 ± 1.49 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | +0.07 ± 0.65 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.51 ± 0.71 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | +0.56 ± 0.60 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.07 ± 0.71 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.51 ± 0.63 |
| residual-cka | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.12 ± 0.58 |
| residual-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | +0.00 ± 0.18 |
| residual-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.09 ± 0.37 |
| residual-cka | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | +0.16 ± 1.03 |
| residual-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.00 ± 0.18 |
| residual-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | +0.00 ± 0.42 |
| residual-cka | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | +0.12 ± 2.03 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.14 ± 0.43 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.49 ± 0.30 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.21 ± 1.17 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | +0.14 ± 0.40 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.42 ± 0.24 |
| residual-cka | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | +0.26 ± 2.19 |
| residual-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.11 ± 0.18 |
| residual-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +1.14 ± 1.10 |
| residual-cka | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +0.79 ± 1.13 |
| residual-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.17 ± 0.16 |
| residual-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.05 ± 0.95 |
| residual-cka | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +0.67 ± 1.37 |
| residual-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.27 ± 0.25 |
| residual-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.10 ± 0.78 |
| residual-cka | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.39 ± 0.99 |
| residual-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.25 ± 0.19 |
| residual-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.12 ± 0.77 |
| residual-cka | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | +0.26 ± 0.85 |
| residual-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.06 ± 0.23 |
| residual-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +1.33 ± 1.42 |
| residual-cka | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +2.28 ± 2.73 |
| residual-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.09 ± 0.26 |
| residual-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +1.10 ± 1.12 |
| residual-cka | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +2.61 ± 1.57 |
| residual-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.21 ± 0.31 |
| residual-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.94 ± 0.65 |
| residual-cka | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.53 ± 2.27 |
| residual-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.25 ± 0.25 |
| residual-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.96 ± 0.70 |
| residual-cka | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | +1.29 ± 2.33 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.19 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.16 ± 0.36 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.51 ± 0.30 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.05 ± 0.16 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | -0.19 ± 0.26 |
| residual-duplicate | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | -0.72 ± 0.85 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.07 ± 0.19 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.51 ± 0.46 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.02 ± 0.06 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.02 ± 0.28 |
| residual-duplicate | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | -1.07 ± 0.62 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.07 ± 0.08 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.09 ± 0.06 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.21 ± 0.37 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | -0.05 ± 0.08 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | -0.02 ± 0.12 |
| residual-duplicate | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -0.95 ± 0.84 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.02 ± 0.28 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.44 ± 0.73 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | +0.00 ± 0.00 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.07 ± 0.24 |
| residual-duplicate | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -1.56 ± 0.65 |
| residual-duplicate | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.19 ± 0.16 |
| residual-duplicate | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +1.34 ± 0.86 |
| residual-duplicate | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +1.05 ± 0.55 |
| residual-duplicate | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.22 ± 0.16 |
| residual-duplicate | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.24 ± 0.52 |
| residual-duplicate | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +1.19 ± 1.20 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.00 ± 0.04 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.02 ± 0.17 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.70 ± 0.68 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.03 ± 0.09 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.05 ± 0.31 |
| residual-duplicate | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.90 ± 0.55 |
| residual-duplicate | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.27 ± 0.13 |
| residual-duplicate | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +1.94 ± 0.93 |
| residual-duplicate | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +3.73 ± 2.24 |
| residual-duplicate | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.28 ± 0.17 |
| residual-duplicate | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +1.81 ± 0.51 |
| residual-duplicate | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +3.83 ± 1.60 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.01 ± 0.06 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.13 ± 0.13 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.76 ± 1.83 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.00 ± 0.13 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.12 ± 0.31 |
| residual-duplicate | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | +0.43 ± 2.19 |
| residual-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.19 ± 0.96 |
| residual-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.33 ± 1.07 |
| residual-independent | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.67 ± 0.84 |
| residual-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.21 ± 0.93 |
| residual-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | -0.35 ± 1.02 |
| residual-independent | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | -0.88 ± 0.84 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.07 ± 0.83 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.12 ± 0.93 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.56 ± 1.07 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.86 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.02 ± 0.97 |
| residual-independent | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | -1.12 ± 0.49 |
| residual-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.19 ± 0.75 |
| residual-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.21 ± 0.75 |
| residual-independent | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.33 ± 1.02 |
| residual-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | -0.16 ± 0.77 |
| residual-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | -0.14 ± 0.70 |
| residual-independent | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -1.07 ± 1.09 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.21 ± 0.78 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.16 ± 0.99 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.63 ± 1.07 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.19 ± 0.77 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.12 ± 0.96 |
| residual-independent | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -1.74 ± 1.12 |
| residual-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | -1.45 ± 0.81 |
| residual-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | -0.31 ± 1.23 |
| residual-independent | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | -0.60 ± 0.83 |
| residual-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | -1.43 ± 0.80 |
| residual-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | -0.40 ± 0.85 |
| residual-independent | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | -0.45 ± 1.13 |
| residual-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.59 ± 0.37 |
| residual-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.56 ± 0.30 |
| residual-independent | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -1.28 ± 0.96 |
| residual-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.56 ± 0.35 |
| residual-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.53 ± 0.11 |
| residual-independent | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | -1.49 ± 0.83 |
| residual-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | -3.31 ± 0.70 |
| residual-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | -1.63 ± 1.05 |
| residual-independent | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +0.15 ± 1.80 |
| residual-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | -3.30 ± 0.68 |
| residual-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | -1.77 ± 0.64 |
| residual-independent | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +0.26 ± 1.87 |
| residual-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | -1.05 ± 0.38 |
| residual-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | -0.93 ± 0.34 |
| residual-independent | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.30 ± 2.17 |
| residual-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -1.06 ± 0.31 |
| residual-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | -0.94 ± 0.26 |
| residual-independent | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | -0.63 ± 2.36 |
| residual-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.19 |
| residual-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.001 | -0.16 ± 0.36 |
| residual-random | breast-cancer | 2 | full | step_size=0.1,tolerance=0.01 | -0.51 ± 0.30 |
| residual-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.12 |
| residual-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.001 | -0.16 ± 0.22 |
| residual-random | breast-cancer | 2 | full | step_size=0.2,tolerance=0.01 | -0.70 ± 0.87 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.0001 | +0.00 ± 0.10 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.001 | -0.05 ± 0.16 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.49 ± 0.43 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.0001 | +0.00 ± 0.10 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.001 | +0.00 ± 0.25 |
| residual-random | breast-cancer | 2 | l64 | step_size=0.2,tolerance=0.01 | -1.09 ± 0.67 |
| residual-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.0001 | -0.05 ± 0.08 |
| residual-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.001 | -0.07 ± 0.08 |
| residual-random | breast-cancer | 4 | full | step_size=0.1,tolerance=0.01 | -0.19 ± 0.33 |
| residual-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.0001 | +0.00 ± 0.10 |
| residual-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.001 | +0.00 ± 0.18 |
| residual-random | breast-cancer | 4 | full | step_size=0.2,tolerance=0.01 | -0.93 ± 0.87 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.02 ± 0.28 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.1,tolerance=0.01 | -0.44 ± 0.73 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.02 ± 0.06 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.05 ± 0.22 |
| residual-random | breast-cancer | 4 | l64 | step_size=0.2,tolerance=0.01 | -1.58 ± 0.62 |
| residual-random | synthetic | 2 | full | step_size=0.1,tolerance=0.0001 | +0.16 ± 0.13 |
| residual-random | synthetic | 2 | full | step_size=0.1,tolerance=0.001 | +1.30 ± 0.78 |
| residual-random | synthetic | 2 | full | step_size=0.1,tolerance=0.01 | +1.01 ± 0.59 |
| residual-random | synthetic | 2 | full | step_size=0.2,tolerance=0.0001 | +0.22 ± 0.10 |
| residual-random | synthetic | 2 | full | step_size=0.2,tolerance=0.001 | +1.20 ± 0.43 |
| residual-random | synthetic | 2 | full | step_size=0.2,tolerance=0.01 | +1.15 ± 1.28 |
| residual-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.0001 | -0.01 ± 0.11 |
| residual-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.001 | +0.02 ± 0.28 |
| residual-random | synthetic | 2 | l64 | step_size=0.1,tolerance=0.01 | -0.70 ± 0.59 |
| residual-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.0001 | -0.00 ± 0.09 |
| residual-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.001 | -0.01 ± 0.43 |
| residual-random | synthetic | 2 | l64 | step_size=0.2,tolerance=0.01 | -0.97 ± 0.43 |
| residual-random | synthetic | 4 | full | step_size=0.1,tolerance=0.0001 | +0.23 ± 0.11 |
| residual-random | synthetic | 4 | full | step_size=0.1,tolerance=0.001 | +1.91 ± 0.94 |
| residual-random | synthetic | 4 | full | step_size=0.1,tolerance=0.01 | +3.69 ± 2.23 |
| residual-random | synthetic | 4 | full | step_size=0.2,tolerance=0.0001 | +0.24 ± 0.13 |
| residual-random | synthetic | 4 | full | step_size=0.2,tolerance=0.001 | +1.73 ± 0.51 |
| residual-random | synthetic | 4 | full | step_size=0.2,tolerance=0.01 | +3.76 ± 1.52 |
| residual-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.0001 | +0.01 ± 0.09 |
| residual-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.001 | +0.13 ± 0.24 |
| residual-random | synthetic | 4 | l64 | step_size=0.1,tolerance=0.01 | +0.76 ± 1.86 |
| residual-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.0001 | -0.01 ± 0.15 |
| residual-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.001 | +0.10 ± 0.47 |
| residual-random | synthetic | 4 | l64 | step_size=0.2,tolerance=0.01 | +0.41 ± 2.06 |
