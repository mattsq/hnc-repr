# U1 nonlinear auxiliary prediction banks

Round 7 found that ridge on predictions of related auxiliary tasks recovered most of the benefit of a learned task prior. It also found a smaller gain from the hidden embeddings of four independently trained nonlinear adapters. U1 compares their predictions and embeddings directly, using the same fitted adapters for both.

## Design

- R6 centre and low-relatedness worlds, each with three seeds. The centre world uses six and 24 auxiliary tasks. The low-relatedness control uses 24. The task generator, 4,000 auxiliary rows, 1,000 auxiliary validation rows and 16-dimensional source anchor follow T3.
- Auxiliary predictors are ridge on the frozen layers, histogram gradient boosting on raw columns and four independently seeded MLP adapters on the frozen layers. The MLPs use T3's 256 hidden units, 16-dimensional embeddings and 3,000-step training with auxiliary validation checkpointing. All predictors in a configuration use the same auxiliary labels.
- From the same four MLPs, the target probe sees the first member's predictions, the mean prediction for each auxiliary task, all predictions concatenated, or all 64 hidden coordinates concatenated. This comparison isolates the choice of readout representation for those models.
- The mixed prediction view combines ridge, boosted and mean MLP predictions with equal kernel weight. The unweighted stack gives equal weight to the mixed view and frozen layers. The mixed prior fits the weight between those two views. Each block is standardised and scaled using only the auxiliary training inputs. Individual predictor fits and their validation R² are recorded in the [tables](tables.md).
- Target probes use T1's kernel ridge, 20 paired draws at 16, 32, 64 and 128 labels per target, and 5,000 test rows. Joint leave-one-out shares hyperparameters across all eight target tasks. The tables also report task-wise leave-one-out and marginal likelihood. No target labels train any auxiliary predictor.

## Results

In the centre world with 24 auxiliary tasks, the **mean of four MLP predictions matched the concatenated hidden embeddings** across the label budgets. Averaging the predictions gave 24 features and a small gain over a single MLP. Concatenating 96 predictions gave essentially the same scores. Combining three predictor families produced similar scores to averaging the MLPs.

| Method | 16 labels | 64 labels | 128 labels |
|---|---:|---:|---:|
| Ridge auxiliary predictions | 0.450 | 0.581 | 0.599 |
| One MLP's auxiliary predictions | 0.455 | 0.593 | 0.611 |
| Mean of four MLP predictions | 0.473 | 0.608 | 0.625 |
| Four MLP predictions concatenated | 0.471 | 0.607 | 0.624 |
| Four MLP embeddings concatenated | 0.462 | 0.608 | 0.626 |
| Mixed predictions | 0.476 | 0.606 | 0.624 |
| Fitted mixture with the frozen layers | 0.471 | 0.604 | 0.623 |

Scores are target R² with joint leave-one-out. At 64 labels, the mean MLP prediction improved on one MLP by 0.014 (paired SE 0.003) and on ridge predictions by 0.026 (SE 0.004). The MLP ensemble also improved auxiliary validation R² from 0.632 for its first member to 0.659. Sharing a probe hyperparameter across eight target tasks stabilised the 16-label results. With task-wise leave-one-out at 16 labels, concatenating predictions reached 0.417, compared with 0.341 for averaging and 0.413 for the hidden embeddings.

With six auxiliary tasks, the MLP ensemble predicted the auxiliary outcomes better than ridge (validation R² 0.668 versus 0.625). At 64 target labels, ridge predictions scored 0.535 and the MLP mean scored 0.517 (paired difference −0.018, SE 0.021). The ability to predict the auxiliary tasks and the breadth of the auxiliary task set both matter for transfer.

With unrelated auxiliary tasks, the MLP mean scored −0.031 at 64 labels. Fitting the mixture weight brought performance back to 0.332, close to 0.339 from the frozen layers alone. At 16 labels, the fitted mixture still cost 0.033 R² on average with joint selection and 0.137 with task-wise selection. Marginal likelihood kept the loss under 0.002 in either case relative to its own frozen-layer baseline at 16 labels.

The 24-task experiment supports a prediction-space explanation for the adapter-bank gain in this setting. Simple averaging is sufficient under joint selection. The three seeds, synthetic task families and fixed boosting configuration limit the scope of the comparison. The MLP ensemble also cost more to fit than the ridge readouts, and it used four model fits in the single-MLP comparison.

## Reproduce

Run from the repository root with the project's dependencies installed. Repeat for seeds 0, 1 and 2.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for world in centre lowrel; do
    for seed in 0 1 2; do
        python -m hnc_repr.experiments.residual_banks nets --world "$world" --seed "$seed"
        python -m hnc_repr.experiments.auxiliary_prediction_bank run --world "$world" --seed "$seed" --aux 24
        if [ "$world" = centre ]; then
            python -m hnc_repr.experiments.auxiliary_prediction_bank run --world "$world" --seed "$seed" --aux 6
        fi
    done
done
python -m hnc_repr.experiments.auxiliary_prediction_bank analyze
```
