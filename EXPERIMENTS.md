# Experiment plan: tabular representation expansion

## Research question

Can one within-table SSL pretraining run be converted into complementary nonlinear feature maps such that low-label, frozen linear probes improve, at a lower construction cost than retraining an ensemble? The source paper establishes representational diversity and task-directed readout steerability in other domains, not this result in tabular data.

## H1: Vanilla continuation adds linear accessibility

First reproduce the pilot on synthetic interaction tasks and several numeric tables. Freeze the anchor and 1, 2, 4, 8 CKA-steered or undirected endpoints. Measure held-out accuracy, AUROC/log loss or regression RMSE as appropriate, and source reconstruction and corruption-mask quality on independent clean/corrupted rows. Compare raw linear models, wider single anchors, multiple anchor layers, independently pretrained encoders and concatenated HNC endpoints. Include the raw features alongside each embedding bank in a separate evaluation. Match representation dimension, number of forward passes and construction compute separately. Evaluate label budgets 16/32/64/128/full (with class coverage), tune probe regularisation using only labelled training/validation rows, report paired differences across at least five seeds. Compare CatBoost or equivalent GBDT as a practical reference, not a linear-probe control.

## H2: Linear complementarity beats CKA

Compare residual novelty and trace-normalised kernel logdet with CKA, random perturbations, perturbation + restoration, ordinary diversity-regularised distillation, and a compute-matched independent ensemble. Use independent rows to estimate out-of-sample residual novelty. Ensure steering rows exceed effective ensemble feature rank. Compare dense and low-rank parameter search. CKA can change without new linear information, and novel residual variance can be nuisance. Report both probe performance and source drift as a Pareto frontier.

## H3: Novelty should be structured

Add marginal or conditional cell corruption, augmentation consistency, masked-column prediction and feature-variance control. Use auxiliary pseudo-tasks such as cross-fitted masked-column regression/classification, where the target column is withheld from input to prevent shortcuts; differentiate through a ridge readout on a disjoint row split. Reward joint ensemble improvement over existing members. Hold out entire auxiliary task families, not only rows, for transfer evaluation. Compare ordinary SSL and HNC at equal compute. Test different source constraints: reconstruction alone, mask prediction alone, both, projector outputs from VICReg/Barlow Twins, and distributional outputs. Exact full reconstruction can constrain the null space tightly; relaxing the constraint requires reporting source degradation.

## Data and benchmark progression

1. Synthetic interaction targets, controlled missingness and correlated nuisance columns (implemented basic synthetic pilot).
2. Small numeric benchmark: sklearn breast cancer (implemented) and user-supplied numeric CSV (adapter implemented).
3. Add mixed numerical/categorical classification and regression from OpenML-CC18, TabZilla or a fixed subset of other tabular benchmarks; use dataset versions and immutable split manifests. Add time/group splitting for operational data. Separate construction data, probe train/validation and test. Exclude target, leakage columns and IDs; audit missingness and group/time leakage.
4. Evaluate VIME-inspired denoising against masked autoencoder, SCARF, VICReg/Barlow Twins and strong numerical/categorical MLP/ResNet encoders. Cross-table pretraining (e.g. schema-aware token encoders) is a distinct later experiment.

## Engineering and reporting

- Implement mixed-type tokenizer, classification/regression probes, low-label repeated splits, nested regularisation tuning, preprocessing persistence, explicit data schema and held-out drift tolerances.
- Profile JVP/VJP and CG; scale damping to spectral norm, log residuals, wall time and memory; add checkpoint/resume.
- Add random/restore and larger-anchor baselines, independent task families, controlled OOD shifts and aggregate reports.
- The initial pilot is a CPU numeric MLP with fixed damping, approximate Gauss–Newton curvature, and fixed probe C. It is not a reproduction of the paper, nor a benchmark result.
- Success means reproducible marginal gains under tight source drift, lower construction cost than independent pretraining, and a useful accuracy/cost trade-off compared with wider and raw-feature baselines.
