# U2 latent recovery audit

T5 found that synthetic tasks generated from the true R6 factors improved few-label transfer. This audit asks how accessible those factors are in representations we can actually fit. It also measures how well the representations support downstream learning when used directly.

## Design

- The R6 centre and low-nonlinearity worlds use the same partitions, three seeds per world and related downstream tasks. The lower mixing frequency makes the observation map easier to invert. The target tasks in both worlds depend on factors 5 to 8. The source outputs depend most strongly on factors 1 to 4 and weakly on factors 5 to 8.
- Input-only representations include random projections, PCA, FastICA within the raw PCA span, and a denoising autoencoder. Each is evaluated at 8 and 16 coordinates. PCA, ICA and the autoencoder see 20,000 rows from the source-pretraining split. The autoencoder selects a checkpoint by masked-input reconstruction error on 1,000 auxiliary validation rows.
- The source-supervised views include all four layers, each layer separately, the exported 16-dimensional embedding and PCA of the concatenated layers. The auxiliary-supervised views are six or 24 ridge predictions from the concatenated layers, using the auxiliary tasks from T3 and U1.
- Two references use simulated factor values. A nonlinear predictor estimates all eight factors from 4,000 auxiliary rows with true factor labels. The other view exposes all eight factors directly. These references measure headroom when factor supervision is available.
- The **factor audit** fits ridge decoders of all eight simulator factors using 4,000 calibration rows and scores on 5,000 separate test rows. It tests linear features and an equal mixture of the linear kernel with 512 random Fourier features approximating an RBF kernel. We also assign each true factor to one signed feature coordinate using calibration correlations, then score those assignments on test rows. That metric measures axis alignment. Joint decoding allows linear combinations of coordinates.
- The **transfer audit** exposes only the downstream probe to target labels. It uses T1's 20 paired label draws, 16 to 128 labels per task and 5,000 test rows. The tables include joint leave-one-out, task-wise leave-one-out and marginal likelihood. The two kernel variants share target label draws. The synthetic task generation experiment belongs to U3.

## Results

In the harder R6 centre world, the frozen layers contain more linearly decodable factor signal than any input-only view tested. A 16-dimensional denoising autoencoder still gives the strongest few-label result without auxiliary labels. It reaches 0.418 downstream R² at 64 labels, compared with 0.184 on raw inputs and 0.362 on the full frozen layers. The paired gains are +0.234 (SE 0.019) over raw inputs and +0.055 (SE 0.027) over the full layers. The larger gain is over the raw inputs.

| View | Centre factor R² | Centre task R² | Lower-mixing factor R² | Lower-mixing task R² |
|---|---:|---:|---:|---:|
| Raw columns | 0.509 | 0.184 | 0.918 | 0.610 |
| Raw PCA, 16 coordinates | 0.302 | 0.166 | 0.834 | 0.608 |
| Denoising, 8 coordinates | 0.340 | 0.247 | 0.555 | 0.388 |
| Denoising, 16 coordinates | **0.568** | **0.418** | **0.955** | **0.712** |
| Exported anchor embedding | 0.318 | 0.155 | 0.414 | 0.203 |
| Anchor layers compressed to 16 principal components | 0.571 | 0.391 | 0.930 | 0.681 |
| Full anchor layers | 0.685 | 0.362 | 0.969 | 0.649 |
| 24 auxiliary ridge predictions | 0.679 | 0.581 | 0.943 | 0.784 |
| Factor-supervised predictor | 0.608 | 0.491 | 0.964 | 0.742 |
| True factors | 1.000 | 0.763 | 1.000 | 0.763 |

Factor R² is the linear diagnostic on the four target factors. Task R² is the linear probe at 64 labels with joint leave-one-out. The lower-mixing world changes the observations while keeping the same tasks and labelled row draws within each seed.

- **The latent signal survives the anchor but becomes harder to read from its export.** In the centre world, the full layers decode target factors at 0.685 R² and the final embedding drops to 0.318. PCA on the layers recovers 0.571 at the same width. An RBF mixture raises embedding decoding to 0.420, leaving a large gap to the full layers.
- **Factor recoverability and few-label transfer give different rankings.** The full layers and the 24 auxiliary predictions decode the target factors at about 0.68 in the centre world, yet reach 0.362 and 0.581 on the downstream tasks. The auxiliary predictions also have stronger coordinate alignment with the target factors (mean matched correlation 0.756 versus 0.433). The 16-coordinate denoising model reaches only 0.387 on that alignment measure, so its advantage can coexist with mixed coordinates.
- **The lower-mixing comparison exposes the effect of the observation map.** Denoising at width 16 approaches the factor-supervised reference on direct factor recovery (0.955 versus 0.964) and comes within 0.051 R² of the true-factor linear probe on downstream tasks at 64 labels. In the harder world the corresponding downstream gap is 0.345. Width 8 is worse in both worlds. A compact code with room for more than the eight signal factors may help when observations also depend on nuisances. The width comparison varies both bottleneck capacity and the resulting optimisation problem.
- **FastICA provided little evidence of axis recovery.** The 16-coordinate FastICA view matched PCA on linear decoding and few-label transfer in both worlds, as expected from the shared span. No centre fit converged under the preset budget, while five of six lower-mixing fits converged. The converged setting still did not show a consistent coordinate-alignment improvement over PCA.

The 16-dimensional denoising view and the input-only PCA compression of pretrained layers give two candidates for U3. Their transfer scores here come from direct probes. The experiment leaves open whether generating tasks on the recovered coordinates adds value over those probes. The results cover two mixing strengths in one simulator and three seeds per setting. The denoising models saw more input rows than the auxiliary readouts saw labelled rows, and the diagnostic factor decoder saw all 4,000 calibration labels. Those budgets answer different questions.

## Reproduce

Run from the repository root with the project's dependencies installed.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for world in centre lownl; do
    for seed in 0 1 2; do
        python -m hnc_repr.experiments.residual_banks nets --world "$world" --seed "$seed"
        python -m hnc_repr.experiments.latent_recovery_audit run --world "$world" --seed "$seed"
    done
done
python -m hnc_repr.experiments.latent_recovery_audit analyze
```

See [tables.md](tables.md) for the factor and downstream probe scores and [raw](raw/) for per-factor and per-task results.
