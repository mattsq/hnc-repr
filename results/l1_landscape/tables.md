## Table 1. Curvature spectrum and null space at the anchor (seed 0)

| model | P | preserved outputs N | N / P | lambda_max | participation ratio | null fraction 1e-3 | null fraction 1e-6 | null fraction 1e-7 | rank(1e-6) / min(N,P) |
|---|---|---|---|---|---|---|---|---|---|
| digits:vime-mlp | 11,536 | 32,768 | 2.84 | 2.01 | 281.6 | 0.790 | 0.480 | 0.480 | 0.520 |
| digits:sup-mlp | 9,530 | 2,560 | 0.27 | 72.3 | 77.7 | 0.931 | 0.758 | 0.742 | 0.902 |
| digits:vime-cnn | 7,536 | 32,768 | 4.35 | 3.58 | 158.0 | 0.726 | 0.258 | 0.204 | 0.742 |
| digits:sup-cnn | 5,530 | 2,560 | 0.46 | 402 | 38.1 | 0.957 | 0.662 | 0.573 | 0.730 |
| california-housing:vime-mlp | 6,636 | 7,168 | 1.08 | 2.98 | 71.1 | 0.921 | 0.628 | 0.522 | 0.372 |
| california-housing:vime-strong | 89,644 | 7,168 | 0.08 | 68.2 | 34.2 | 0.994 | 0.945 | 0.932 | 0.682 |
| california-housing:sup-mlp | 6,177 | 256 | 0.04 | 8.29 | 8.0 | 0.990 | 0.963 | 0.960 | 0.883 |
| adult:vime-mlp | 14,966 | 50,688 | 3.39 | 0.646 | 195.5 | 0.903 | 0.576 | 0.538 | 0.424 |
| adult:vime-strong | 155,094 | 12,672 | 0.08 | 0.698 | 579.8 | 0.969 | 0.920 | 0.920 | 0.984 |
| adult:sup-mlp | 11,634 | 512 | 0.04 | 1.12e+03 | 7.8 | 0.990 | 0.976 | 0.971 | 0.543 |

## Table 2. What null-space directions do to the 16-d representation (held-out rows)

| model | cutoff | rep motion, null / random | non-affine share, null | non-affine share, random | non-affine motion, null / random | non-affine eff. dim (of 64) |
|---|---|---|---|---|---|---|
| digits:vime-mlp | 1e-06 | 0.247 | 0.140 | 0.141 | 0.0346 | 59.6 |
| digits:vime-mlp | 0.001 | 0.236 | 0.318 | 0.141 | 0.0751 | 60.9 |
| digits:sup-mlp | 1e-06 | 0.570 | 0.079 | 0.207 | 0.0450 | 54.4 |
| digits:sup-mlp | 0.001 | 0.549 | 0.134 | 0.207 | 0.0734 | 58.0 |
| digits:vime-cnn | 1e-06 | 0.296 | 0.026 | 0.107 | 0.0076 | 60.1 |
| digits:vime-cnn | 0.001 | 0.203 | 0.256 | 0.107 | 0.0520 | 60.4 |
| digits:sup-cnn | 1e-06 | 0.687 | 0.040 | 0.054 | 0.0273 | 43.5 |
| digits:sup-cnn | 0.001 | 0.538 | 0.058 | 0.054 | 0.0314 | 53.0 |
| california-housing:vime-mlp | 1e-06 | 0.399 | 0.005 | 0.067 | 0.0022 | 52.8 |
| california-housing:vime-mlp | 0.001 | 0.385 | 0.068 | 0.067 | 0.0262 | 56.5 |
| california-housing:vime-strong | 1e-06 | 0.113 | 0.239 | 0.192 | 0.0270 | 59.2 |
| california-housing:vime-strong | 0.001 | 0.375 | 0.284 | 0.192 | 0.1065 | 57.1 |
| california-housing:sup-mlp | 1e-06 | 0.527 | 0.074 | 0.129 | 0.0392 | 52.6 |
| california-housing:sup-mlp | 0.001 | 0.534 | 0.088 | 0.129 | 0.0468 | 52.9 |
| adult:vime-mlp | 1e-06 | 0.285 | 0.051 | 0.085 | 0.0145 | 54.0 |
| adult:vime-mlp | 0.001 | 0.283 | 0.224 | 0.085 | 0.0636 | 59.9 |
| adult:vime-strong | 1e-06 | 0.353 | 0.509 | 0.281 | 0.1797 | 61.1 |
| adult:vime-strong | 0.001 | 0.409 | 0.474 | 0.281 | 0.1935 | 60.7 |
| adult:sup-mlp | 1e-06 | 0.232 | 0.222 | 0.299 | 0.0515 | 36.0 |
| adult:sup-mlp | 0.001 | 0.270 | 0.301 | 0.299 | 0.0814 | 38.9 |

## Table 3. Mode connectivity between two seeds (training loss)

| model | endpoint loss | untrained loss | linear barrier (rel.) | Bezier barrier (rel.) | seed-to-seed CKA | seed-to-seed affine R2 | seed weight distance |
|---|---|---|---|---|---|---|---|
| digits:vime-mlp | 0.9696 | 1.6356 | 0.767 | 0.042 | 0.944 | 0.966 | 1.386 |
| digits:sup-mlp | 0.0001 | 2.3236 | 0.330 | 0.000 | 0.742 | 0.943 | 1.374 |
| digits:vime-cnn | 1.0050 | 1.6393 | 0.836 | 0.072 | 0.955 | 0.983 | 1.375 |
| digits:sup-cnn | 0.0003 | 2.3121 | 0.560 | 0.006 | 0.970 | 0.973 | 1.396 |
| california-housing:vime-mlp | 0.7746 | 1.3494 | 0.712 | 0.028 | 0.978 | 0.989 | 1.382 |
| california-housing:vime-strong | 0.6691 | 1.3275 | 0.827 | 0.073 | 0.985 | 0.984 | 1.396 |
| california-housing:sup-mlp | 0.2150 | 1.0372 | 0.868 | 0.030 | 0.978 | 0.964 | 1.401 |
| adult:vime-mlp | 0.6573 | 0.8406 | 0.386 | 0.006 | 0.963 | 0.971 | 1.337 |
| adult:vime-strong | 0.6376 | 0.8276 | 0.594 | 0.046 | 0.940 | 0.899 | 1.398 |
| adult:sup-mlp | 0.1500 | 0.7583 | 0.236 | 0.035 | 0.976 | 0.984 | 1.388 |

## Table 4. Null-space walks: 150 steps of 0.2 % of the weight norm, drift tolerance output R2 >= 0.995 on preserved rows

| model | walk | accepted | weight change | held-out output R2 | CKA to anchor | affine R2 to anchor | seed-to-seed CKA | weight change when CKA first falls below seed pair |
|---|---|---|---|---|---|---|---|---|
| digits:vime-mlp | random | 150 | 0.0236 | 0.9999 | 1.000 | 1.000 | 0.944 | never |
| digits:vime-mlp | cka | 150 | 0.2175 | 0.9943 | 0.341 | 0.990 | 0.944 | 0.0374 (step 20) |
| digits:vime-mlp | residual | 150 | 0.2448 | 0.9919 | 0.216 | 0.746 | 0.944 | 0.1240 (step 70) |
| digits:sup-mlp | random | 150 | 0.0244 | 1.0000 (agree 1.000) | 1.000 | 1.000 | 0.742 | never |
| digits:sup-mlp | cka | 150 | 0.2547 | 0.9986 (agree 0.989) | 0.420 | 0.998 | 0.742 | 0.1450 (step 80) |
| digits:sup-mlp | residual | 150 | 0.2790 | 0.9991 (agree 0.994) | 0.937 | 0.959 | 0.742 | never |
| digits:vime-cnn | random | 150 | 0.0242 | 1.0000 | 1.000 | 1.000 | 0.955 | never |
| digits:vime-cnn | cka | 150 | 0.2550 | 0.9975 | 0.546 | 0.995 | 0.955 | 0.0567 (step 30) |
| digits:vime-cnn | residual | 150 | 0.2642 | 0.9945 | 0.708 | 0.905 | 0.955 | 0.1822 (step 100) |
| digits:sup-cnn | random | 150 | 0.0243 | 1.0000 (agree 0.994) | 1.000 | 1.000 | 0.970 | never |
| digits:sup-cnn | cka | 150 | 0.2654 | 0.9998 (agree 0.994) | 0.706 | 1.000 | 0.970 | 0.0574 (step 30) |
| digits:sup-cnn | residual | 150 | 0.2883 | 0.9999 (agree 0.989) | 0.842 | 0.871 | 0.970 | 0.2130 (step 110) |
| california-housing:vime-mlp | random | 150 | 0.0240 | 1.0000 | 1.000 | 1.000 | 0.978 | never |
| california-housing:vime-mlp | cka | 150 | 0.2510 | 0.9916 | 0.545 | 0.998 | 0.978 | 0.0180 (step 10) |
| california-housing:vime-mlp | residual | 150 | 0.2707 | 0.9934 | 0.137 | 0.424 | 0.978 | 0.1098 (step 60) |
| california-housing:vime-strong | random | 150 | 0.0245 | 0.9999 | 1.000 | 1.000 | 0.985 | never |
| california-housing:vime-strong | cka | 150 | 0.1158 | 0.9417 | 0.362 | 0.850 | 0.985 | 0.0177 (step 10) |
| california-housing:vime-strong | residual | 150 | 0.0959 | 0.9676 | 0.186 | 0.571 | 0.985 | 0.0361 (step 20) |
| california-housing:sup-mlp | random | 150 | 0.0245 | 1.0000 | 1.000 | 1.000 | 0.978 | never |
| california-housing:sup-mlp | cka | 150 | 0.2642 | 0.9952 | 0.018 | 0.904 | 0.978 | 0.0559 (step 30) |
| california-housing:sup-mlp | residual | 150 | 0.2457 | 0.9947 | 0.359 | 0.607 | 0.978 | 0.0734 (step 40) |
| adult:vime-mlp | random | 150 | 0.0245 | 0.9999 | 1.000 | 1.000 | 0.963 | never |
| adult:vime-mlp | cka | 150 | 0.2032 | 0.9866 | 0.433 | 0.981 | 0.963 | 0.0377 (step 20) |
| adult:vime-mlp | residual | 150 | 0.0925 | 0.9959 | 0.669 | 0.995 | 0.963 | 0.0521 (step 30) |
| adult:vime-strong | random | 150 | 0.0245 | 0.9997 | 1.000 | 1.000 | 0.940 | never |
| adult:vime-strong | cka | 150 | 0.1001 | 0.9580 | 0.296 | 0.853 | 0.940 | 0.0359 (step 20) |
| adult:vime-strong | residual | 150 | 0.0669 | 0.9679 | 0.862 | 0.890 | 0.940 | 0.0539 (step 30) |
| adult:sup-mlp | random | 150 | 0.0245 | 1.0000 (agree 1.000) | 1.000 | 1.000 | 0.976 | never |
| adult:sup-mlp | cka | 150 | 0.2716 | 0.9933 (agree 0.949) | 0.452 | 0.976 | 0.976 | 0.0771 (step 40) |
| adult:sup-mlp | residual | 150 | 0.2708 | 0.9786 (agree 0.945) | 0.161 | 0.678 | 0.976 | 0.1441 (step 80) |
