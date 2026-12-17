# Experiment plan: tabular representation expansion

## Research question

Can one within-table SSL pretraining run be converted into complementary nonlinear feature maps such that low-label, frozen linear probes improve, at a lower construction cost than retraining an ensemble? The source paper establishes representational diversity and task-directed readout steerability in other domains, not this result in tabular data.

## Status after round 3b (December 2026)

| hypothesis | status after round 3b | evidence |
|---|---|---|
| H1 | Not supported, on any anchor (including wide residual SSL anchors), walk length or readout | [E1](results/e1_h1_sweep/REPORT.md), [E3](results/e3_benchmark/REPORT.md), [F3](results/f3_strong_anchor/REPORT.md), [K3](results/k3_ssl_anchors/REPORT.md), [K5](results/k5_anchor_prior_probes/REPORT.md) |
| H2 | Partly supported: steering beats CKA and random directions on synthetic at full labels; on wide anchors and in the latent-factor world, label-free banks tie random-direction and independent banks | [E2](results/e2_h2_pareto/REPORT.md), [F2](results/f2_protocol/REPORT.md), [K2](results/k2_latent_factors/REPORT.md), [K3](results/k3_ssl_anchors/REPORT.md) |
| H3 | Not supported for masked-column pseudo-tasks; label-guided readout steering works in a controlled world but surfaces existing information | [E5](results/e5_h3_structured/REPORT.md), [K2](results/k2_latent_factors/REPORT.md) |

Round 3b (K1 to K5) tested an external critique of the design. K1 confirmed that with full-rank heads near-null-space motion is 88 to 96 % affine in the anchor, so a linear probe cannot use it, and found that real freedom needs fewer preserved outputs than probed dimensions. K3 built wide residual SSL anchors that give that freedom; wide VIME is the best anchor so far, but no steered bank beats an independent ensemble or a drift-matched random walk at any layer. K4 showed that long walks with drift-only acceptance move further than independent training at near-preserved function, but probe gain peaks near step 25. K2 reproduced the paper's task-directed readout effect in a latent-factor world, and K5 showed that an anchor-centred readout removes low-label losses but finds low-label gains only on synthetic. The 10-table K3 sweep was skipped.

Rounds 4 to 6 (few-label and label-free steering, nonlinear probes, the anchor discard test, an aircraft cruise-setting task, novelty alignment, null-space tangent features and a favourable latent-reuse world) found no setting where HNC beats the simplest competing method. None of the statuses above improves. The project's conclusion, a negative result, is in the [synthesis report](results/synthesis/REPORT.md).

Round 7 (T1 to T6) left HNC and tested task-aligned priors and adapters. Related, labelled auxiliary tasks help few-label probes, mainly as stacking of their predictions; label-free pseudo-tasks, episodic adapters and residual-prediction banks do not beat that. Summary in the first section of the [synthesis report](results/synthesis/REPORT.md).

### Status after round 1

| hypothesis | round 1 status | evidence |
|---|---|---|
| H1 | Not supported | [E1](results/e1_h1_sweep/REPORT.md), [E3](results/e3_benchmark/REPORT.md) |
| H2 | Partly supported: synthetic, full labels only | [E2](results/e2_h2_pareto/REPORT.md), with [E1](results/e1_h1_sweep/REPORT.md) and [E5](results/e5_h3_structured/REPORT.md) |
| H3 | Not supported | [E5](results/e5_h3_structured/REPORT.md) |

Solver work is in [E4](results/e4_solver/REPORT.md). The cross-experiment synthesis, with tables that line up comparable cells and mark the probe each number used, is [results/synthesis/REPORT.md](results/synthesis/REPORT.md). Round 2 addressed the open problems round 1 found: the CG-steps disagreement between E2 and E4 ([F1](results/f1_cg_regimes/REPORT.md): tolerance-dependent, use `cg_steps=50`, compare at matched drift), the duplicated-block probe artefact and in-sample novelty inflation ([F2](results/f2_protocol/REPORT.md): new duplication-invariant tuned probe, no breast-cancer gain survives), and the weak 300-step anchor ([F3](results/f3_strong_anchor/REPORT.md): a stronger anchor helps HNC beat the anchor at full labels on up to 6 of 10 tables, but never a single wider anchor). None of the round 1 statuses above changes; see the "Round 2 update" in the synthesis report.

## H1: Vanilla continuation adds linear accessibility

First reproduce the pilot on synthetic interaction tasks and several numeric tables. Freeze the anchor and 1, 2, 4, 8 CKA-steered or undirected endpoints. Measure held-out accuracy, AUROC/log loss or regression RMSE as appropriate, and source reconstruction and corruption-mask quality on independent clean/corrupted rows. Compare raw linear models, wider single anchors, multiple anchor layers, independently pretrained encoders and concatenated HNC endpoints. Include the raw features alongside each embedding bank in a separate evaluation. Match representation dimension, number of forward passes and construction compute separately. Evaluate label budgets 16/32/64/128/full (with class coverage), tune probe regularisation using only labelled training/validation rows, report paired differences across at least five seeds. Compare CatBoost or equivalent GBDT as a practical reference, not a linear-probe control.

**Round 1 status: not supported.** With tuned probes (E1), no bank of 1 to 8 endpoints beats the anchor or an independent ensemble at 16 to 128 labels on synthetic or breast-cancer. Gains appear only on synthetic with full labels (residual, 4 members: +8.3 points over the anchor), and a single wider anchor of matching embedding size does as well. On eight real tables with a fixed-C probe and full labels (E3), HNC beats the anchor on three regression tables but never beats the independent ensemble, and the raw linear probe beats the 300-step anchor on six of eight. HNC members cost 0.9 to 2.9 times an independent pretraining run, because pretraining takes only 0.4 s. Not yet done: multiple anchor layers, compute-matched forward passes, GBDT reference. Reports: [E1](results/e1_h1_sweep/REPORT.md), [E3](results/e3_benchmark/REPORT.md); next: F3 (stronger anchor, fair retest).

## H2: Linear complementarity beats CKA

Compare residual novelty and trace-normalised kernel logdet with CKA, random perturbations, perturbation + restoration, ordinary diversity-regularised distillation, and a compute-matched independent ensemble. Use independent rows to estimate out-of-sample residual novelty. Ensure steering rows exceed effective ensemble feature rank. Compare dense and low-rank parameter search. CKA can change without new linear information, and novel residual variance can be nuisance. Report both probe performance and source drift as a Pareto frontier.

**Round 1 status: partly supported, only for synthetic data with full labels.** E2's drift frontiers order logdet ≥ residual > CKA > random ≈ perturb-then-restore ≈ duplicated anchor (logdet minus CKA +4.1 ± 1.2 points at 4 members), and E1 (tuned probe) and E5 agree on that ordering. At 64 labels the ordering disappears and CKA is as good or better. Breast-cancer cannot separate any method once the duplicated-anchor control is applied. Diversity-regularised distillation needs about 25 times the drift of logdet for similar gain. In-sample residual novelty overstates out-of-sample novelty by 1.2 to 1.9 times for novelty-seeking objectives. Not yet done: low-rank parameter search, drift-matched comparison under a duplication-invariant probe. Report: [E2](results/e2_h2_pareto/REPORT.md); next: F1 (CG regimes, matched drift) and F2 (probe protocol).

## H3: Novelty should be structured

Add marginal or conditional cell corruption, augmentation consistency, masked-column prediction and feature-variance control. Use auxiliary pseudo-tasks such as cross-fitted masked-column regression/classification, where the target column is withheld from input to prevent shortcuts; differentiate through a ridge readout on a disjoint row split. Reward joint ensemble improvement over existing members. Hold out entire auxiliary task families, not only rows, for transfer evaluation. Compare ordinary SSL and HNC at equal compute. Test different source constraints: reconstruction alone, mask prediction alone, both, projector outputs from VICReg/Barlow Twins, and distributional outputs. Exact full reconstruction can constrain the null space tightly; relaxing the constraint requires reporting source degradation.

**Round 1 status: not supported for masked-column pseudo-tasks.** E5 steered on cross-fitted masked-column ridge prediction with whole column families held out. The objective improves its own steering columns but not held-out families or downstream probes relative to residual novelty, and is worse on synthetic with full labels at 4 members (−1.6 ± 0.8 points at tolerance 1e-3); the verdict holds with 50 CG steps and with stronger steering. Not yet done: augmentation consistency, alternative source constraints (mask only, reconstruction only, VICReg/Barlow Twins projectors), rotating steering columns. Report: [E5](results/e5_h3_structured/REPORT.md).

## Data and benchmark progression

1. Synthetic interaction targets, controlled missingness and correlated nuisance columns (implemented basic synthetic pilot).
2. Small numeric benchmark: sklearn breast cancer (implemented) and user-supplied numeric CSV (adapter implemented).
3. Add mixed numerical/categorical classification and regression from OpenML-CC18, TabZilla or a fixed subset of other tabular benchmarks; use dataset versions and immutable split manifests. (Partly implemented in E3: eight tables with checksum-verified manifests in `data/manifests/`; OpenML is not reachable from the current environment, so sources are GitHub mirrors and scikit-learn loaders.) Add time/group splitting for operational data. Separate construction data, probe train/validation and test. Exclude target, leakage columns and IDs; audit missingness and group/time leakage.
4. Evaluate VIME-inspired denoising against masked autoencoder, SCARF, VICReg/Barlow Twins and strong numerical/categorical MLP/ResNet encoders. Cross-table pretraining (e.g. schema-aware token encoders) is a distinct later experiment.

## Engineering and reporting

- Implement mixed-type tokenizer, classification/regression probes, low-label repeated splits, nested regularisation tuning, preprocessing persistence, explicit data schema and held-out drift tolerances. (Done in round 1: one-hot mixed-type encoding and manifests (E3), ridge regression probe (E3), nested-tuned probes and label draws (E1), repeated 50/50 probe resplits (E2).)
- Profile JVP/VJP and CG; scale damping to spectral norm, log residuals, wall time and memory; add checkpoint/resume. (Done in E4 except memory logging and checkpoint/resume: relative damping gave no benefit; the default 12 CG steps do not solve the projection; the recommended CG budget is pending F1.)
- Add random/restore and larger-anchor baselines, independent task families, controlled OOD shifts and aggregate reports.
- The initial pilot is a CPU numeric MLP with fixed damping, approximate Gauss–Newton curvature, and fixed probe C. It is not a reproduction of the paper, nor a benchmark result.
- Success means reproducible marginal gains under tight source drift, lower construction cost than independent pretraining, and a useful accuracy/cost trade-off compared with wider and raw-feature baselines.
