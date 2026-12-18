# U1 auxiliary prediction bank results

Target R² averaged over tasks, label draws and seeds. Paired differences are computed per seed. Joint LOO uses one hyperparameter choice across the eight target tasks. Task-wise LOO tunes separately for each target.

## centre, 6 auxiliary tasks, 3000 MLP steps, 3 seeds

| Auxiliary predictor | Validation R² | Fit seconds |
|---|---:|---:|
| ridge_predictions | 0.625 | 1.8 |
| boosted_predictions | 0.491 | 10.9 |
| mlp_1 | 0.643 | 17.4 |
| mlp_2 | 0.645 | 22.3 |
| mlp_3 | 0.645 | 20.3 |
| mlp_4 | 0.645 | 18.0 |
| mlp_predictions_mean | 0.668 | 78.0 |

### Joint LOO

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.009 | 0.094 | 0.184 | 0.270 |
| anchor_layers | 0.089 | 0.253 | 0.362 | 0.452 |
| ridge_predictions | 0.396 | 0.495 | 0.535 | 0.553 |
| boosted_predictions | 0.232 | 0.337 | 0.370 | 0.396 |
| mlp_predictions_single | 0.351 | 0.450 | 0.494 | 0.515 |
| mlp_predictions_mean | 0.378 | 0.474 | 0.517 | 0.537 |
| mlp_predictions_concat | 0.351 | 0.467 | 0.512 | 0.533 |
| mlp_embeddings_concat | 0.375 | 0.469 | 0.516 | 0.544 |
| mixed_predictions | 0.378 | 0.489 | 0.531 | 0.558 |
| mixed_stack | 0.368 | 0.473 | 0.523 | 0.562 |
| ridge_prior | 0.389 | 0.489 | 0.535 | 0.560 |
| mixed_prior | 0.376 | 0.485 | 0.535 | 0.568 |
| boosted_prior | 0.205 | 0.329 | 0.376 | 0.412 |

| Paired difference, mean (SE) | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| mlp_predictions_mean − mlp_predictions_single | +0.027 (0.002) | +0.023 (0.002) | +0.023 (0.001) | +0.022 (0.001) |
| mlp_predictions_concat − mlp_predictions_mean | -0.028 (0.012) | -0.007 (0.003) | -0.005 (0.000) | -0.004 (0.002) |
| mlp_predictions_concat − mlp_embeddings_concat | -0.024 (0.014) | -0.002 (0.002) | -0.004 (0.002) | -0.010 (0.005) |
| mlp_predictions_mean − ridge_predictions | -0.018 (0.031) | -0.021 (0.021) | -0.018 (0.021) | -0.016 (0.021) |
| mixed_predictions − ridge_predictions | -0.019 (0.003) | -0.006 (0.009) | -0.004 (0.007) | +0.004 (0.006) |
| mixed_prior − mixed_stack | +0.008 (0.014) | +0.012 (0.005) | +0.011 (0.002) | +0.006 (0.001) |
| mixed_prior − anchor_layers | +0.287 (0.037) | +0.232 (0.036) | +0.172 (0.029) | +0.116 (0.019) |

### Task-wise LOO

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.016 | 0.063 | 0.157 | 0.225 |
| anchor_layers | 0.073 | 0.239 | 0.358 | 0.449 |
| ridge_predictions | 0.345 | 0.484 | 0.532 | 0.552 |
| boosted_predictions | 0.162 | 0.323 | 0.364 | 0.395 |
| mlp_predictions_single | 0.298 | 0.443 | 0.491 | 0.514 |
| mlp_predictions_mean | 0.333 | 0.463 | 0.514 | 0.537 |
| mlp_predictions_concat | 0.250 | 0.420 | 0.503 | 0.531 |
| mlp_embeddings_concat | 0.323 | 0.425 | 0.493 | 0.540 |
| mixed_predictions | 0.187 | 0.447 | 0.523 | 0.556 |
| mixed_stack | 0.353 | 0.467 | 0.517 | 0.560 |
| ridge_prior | 0.329 | 0.462 | 0.523 | 0.554 |
| mixed_prior | 0.189 | 0.436 | 0.518 | 0.561 |
| boosted_prior | 0.129 | 0.286 | 0.350 | 0.380 |

### Marginal likelihood

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.055 | -0.003 | 0.121 | 0.258 |
| anchor_layers | -0.053 | 0.079 | 0.335 | 0.442 |
| ridge_predictions | 0.142 | 0.444 | 0.525 | 0.552 |
| boosted_predictions | 0.022 | 0.242 | 0.358 | 0.395 |
| mlp_predictions_single | 0.121 | 0.385 | 0.488 | 0.514 |
| mlp_predictions_mean | 0.135 | 0.421 | 0.509 | 0.536 |
| mlp_predictions_concat | 0.131 | 0.418 | 0.506 | 0.533 |
| mlp_embeddings_concat | 0.132 | 0.426 | 0.510 | 0.542 |
| mixed_predictions | 0.149 | 0.439 | 0.526 | 0.558 |
| mixed_stack | 0.117 | 0.424 | 0.516 | 0.557 |
| ridge_prior | 0.153 | 0.448 | 0.525 | 0.557 |
| mixed_prior | 0.159 | 0.447 | 0.527 | 0.565 |
| boosted_prior | 0.023 | 0.242 | 0.361 | 0.408 |

## centre, 24 auxiliary tasks, 3000 MLP steps, 3 seeds

| Auxiliary predictor | Validation R² | Fit seconds |
|---|---:|---:|
| ridge_predictions | 0.619 | 1.9 |
| boosted_predictions | 0.483 | 49.3 |
| mlp_1 | 0.632 | 21.0 |
| mlp_2 | 0.629 | 21.0 |
| mlp_3 | 0.630 | 21.0 |
| mlp_4 | 0.627 | 21.5 |
| mlp_predictions_mean | 0.659 | 84.5 |

### Joint LOO

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.009 | 0.094 | 0.184 | 0.270 |
| anchor_layers | 0.089 | 0.253 | 0.362 | 0.452 |
| ridge_predictions | 0.450 | 0.548 | 0.581 | 0.599 |
| boosted_predictions | 0.331 | 0.440 | 0.477 | 0.500 |
| mlp_predictions_single | 0.455 | 0.555 | 0.593 | 0.611 |
| mlp_predictions_mean | 0.473 | 0.571 | 0.608 | 0.625 |
| mlp_predictions_concat | 0.471 | 0.572 | 0.607 | 0.624 |
| mlp_embeddings_concat | 0.462 | 0.573 | 0.608 | 0.626 |
| mixed_predictions | 0.476 | 0.569 | 0.606 | 0.624 |
| mixed_stack | 0.443 | 0.539 | 0.579 | 0.608 |
| ridge_prior | 0.440 | 0.543 | 0.579 | 0.598 |
| mixed_prior | 0.471 | 0.566 | 0.604 | 0.623 |
| boosted_prior | 0.313 | 0.434 | 0.477 | 0.499 |

| Paired difference, mean (SE) | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| mlp_predictions_mean − mlp_predictions_single | +0.018 (0.010) | +0.016 (0.002) | +0.014 (0.003) | +0.014 (0.002) |
| mlp_predictions_concat − mlp_predictions_mean | -0.002 (0.004) | +0.000 (0.001) | -0.000 (0.001) | -0.001 (0.000) |
| mlp_predictions_concat − mlp_embeddings_concat | +0.009 (0.003) | -0.001 (0.001) | -0.001 (0.001) | -0.002 (0.001) |
| mlp_predictions_mean − ridge_predictions | +0.022 (0.008) | +0.024 (0.007) | +0.026 (0.004) | +0.025 (0.005) |
| mixed_predictions − ridge_predictions | +0.026 (0.009) | +0.022 (0.005) | +0.025 (0.003) | +0.025 (0.006) |
| mixed_prior − mixed_stack | +0.028 (0.003) | +0.027 (0.002) | +0.025 (0.001) | +0.015 (0.001) |
| mixed_prior − anchor_layers | +0.382 (0.034) | +0.313 (0.023) | +0.241 (0.017) | +0.171 (0.012) |

### Task-wise LOO

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.016 | 0.063 | 0.157 | 0.225 |
| anchor_layers | 0.073 | 0.239 | 0.358 | 0.449 |
| ridge_predictions | 0.267 | 0.495 | 0.571 | 0.596 |
| boosted_predictions | 0.204 | 0.381 | 0.469 | 0.497 |
| mlp_predictions_single | 0.207 | 0.512 | 0.587 | 0.609 |
| mlp_predictions_mean | 0.341 | 0.526 | 0.599 | 0.622 |
| mlp_predictions_concat | 0.417 | 0.535 | 0.594 | 0.621 |
| mlp_embeddings_concat | 0.413 | 0.534 | 0.591 | 0.622 |
| mixed_predictions | 0.422 | 0.537 | 0.589 | 0.620 |
| mixed_stack | 0.428 | 0.531 | 0.573 | 0.604 |
| ridge_prior | 0.277 | 0.479 | 0.562 | 0.591 |
| mixed_prior | 0.409 | 0.522 | 0.576 | 0.614 |
| boosted_prior | 0.195 | 0.353 | 0.443 | 0.471 |

### Marginal likelihood

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.055 | -0.003 | 0.121 | 0.258 |
| anchor_layers | -0.053 | 0.079 | 0.335 | 0.442 |
| ridge_predictions | 0.206 | 0.531 | 0.581 | 0.599 |
| boosted_predictions | 0.083 | 0.393 | 0.476 | 0.497 |
| mlp_predictions_single | 0.231 | 0.545 | 0.593 | 0.611 |
| mlp_predictions_mean | 0.259 | 0.565 | 0.608 | 0.625 |
| mlp_predictions_concat | 0.254 | 0.561 | 0.606 | 0.623 |
| mlp_embeddings_concat | 0.243 | 0.561 | 0.607 | 0.625 |
| mixed_predictions | 0.248 | 0.559 | 0.602 | 0.623 |
| mixed_stack | 0.172 | 0.512 | 0.570 | 0.597 |
| ridge_prior | 0.216 | 0.522 | 0.575 | 0.595 |
| mixed_prior | 0.257 | 0.551 | 0.596 | 0.619 |
| boosted_prior | 0.087 | 0.383 | 0.468 | 0.493 |

## lowrel, 24 auxiliary tasks, 3000 MLP steps, 3 seeds

| Auxiliary predictor | Validation R² | Fit seconds |
|---|---:|---:|
| ridge_predictions | 0.580 | 1.9 |
| boosted_predictions | 0.444 | 49.5 |
| mlp_1 | 0.595 | 21.2 |
| mlp_2 | 0.594 | 21.1 |
| mlp_3 | 0.593 | 20.8 |
| mlp_4 | 0.588 | 21.3 |
| mlp_predictions_mean | 0.622 | 84.4 |

### Joint LOO

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.006 | 0.085 | 0.165 | 0.250 |
| anchor_layers | 0.081 | 0.225 | 0.339 | 0.419 |
| ridge_predictions | -0.121 | -0.058 | -0.027 | -0.025 |
| boosted_predictions | -0.088 | -0.047 | -0.024 | -0.015 |
| mlp_predictions_single | -0.110 | -0.050 | -0.023 | -0.013 |
| mlp_predictions_mean | -0.089 | -0.050 | -0.031 | -0.016 |
| mlp_predictions_concat | -0.112 | -0.049 | -0.030 | -0.003 |
| mlp_embeddings_concat | -0.089 | -0.071 | -0.039 | -0.007 |
| mixed_predictions | -0.091 | -0.056 | -0.029 | -0.016 |
| mixed_stack | -0.031 | 0.151 | 0.306 | 0.406 |
| ridge_prior | 0.028 | 0.213 | 0.336 | 0.417 |
| mixed_prior | 0.047 | 0.218 | 0.332 | 0.417 |
| boosted_prior | -0.039 | 0.067 | 0.161 | 0.249 |

| Paired difference, mean (SE) | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| mlp_predictions_mean − mlp_predictions_single | +0.021 (0.003) | +0.000 (0.015) | -0.008 (0.006) | -0.002 (0.002) |
| mlp_predictions_concat − mlp_predictions_mean | -0.023 (0.020) | +0.001 (0.008) | +0.001 (0.008) | +0.013 (0.012) |
| mlp_predictions_concat − mlp_embeddings_concat | -0.023 (0.028) | +0.021 (0.013) | +0.010 (0.004) | +0.004 (0.002) |
| mlp_predictions_mean − ridge_predictions | +0.032 (0.030) | +0.008 (0.010) | -0.004 (0.004) | +0.010 (0.004) |
| mixed_predictions − ridge_predictions | +0.030 (0.018) | +0.002 (0.011) | -0.003 (0.004) | +0.009 (0.005) |
| mixed_prior − mixed_stack | +0.078 (0.024) | +0.066 (0.003) | +0.026 (0.008) | +0.011 (0.004) |
| mixed_prior − anchor_layers | -0.033 (0.014) | -0.007 (0.004) | -0.007 (0.003) | -0.002 (0.001) |

### Task-wise LOO

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.013 | 0.062 | 0.136 | 0.241 |
| anchor_layers | 0.068 | 0.214 | 0.333 | 0.415 |
| ridge_predictions | -0.386 | -0.129 | -0.053 | -0.036 |
| boosted_predictions | -0.216 | -0.134 | -0.042 | -0.017 |
| mlp_predictions_single | -0.470 | -0.089 | -0.047 | -0.020 |
| mlp_predictions_mean | -0.363 | -0.133 | -0.050 | -0.028 |
| mlp_predictions_concat | -0.248 | -0.139 | -0.093 | -0.015 |
| mlp_embeddings_concat | -0.223 | -0.135 | -0.112 | -0.017 |
| mixed_predictions | -0.228 | -0.154 | -0.082 | -0.022 |
| mixed_stack | -0.038 | 0.140 | 0.303 | 0.402 |
| ridge_prior | -0.197 | 0.162 | 0.315 | 0.408 |
| mixed_prior | -0.068 | 0.137 | 0.313 | 0.407 |
| boosted_prior | -0.132 | -0.031 | 0.096 | 0.236 |

### Marginal likelihood

| Method | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| raw | -0.050 | 0.004 | 0.111 | 0.238 |
| anchor_layers | -0.049 | 0.084 | 0.311 | 0.409 |
| ridge_predictions | -0.051 | -0.027 | -0.014 | -0.008 |
| boosted_predictions | -0.051 | -0.027 | -0.017 | -0.008 |
| mlp_predictions_single | -0.051 | -0.027 | -0.014 | -0.008 |
| mlp_predictions_mean | -0.051 | -0.027 | -0.014 | -0.008 |
| mlp_predictions_concat | -0.051 | -0.027 | -0.014 | -0.008 |
| mlp_embeddings_concat | -0.051 | -0.027 | -0.014 | -0.008 |
| mixed_predictions | -0.051 | -0.027 | -0.014 | -0.008 |
| mixed_stack | -0.050 | 0.001 | 0.246 | 0.394 |
| ridge_prior | -0.049 | 0.083 | 0.309 | 0.409 |
| mixed_prior | -0.049 | 0.082 | 0.308 | 0.408 |
| boosted_prior | -0.050 | 0.004 | 0.107 | 0.237 |
