# hnc-repr

Research prototype: **null-space representation expansion for tabular linear probes**.

Can one pretrained encoder be converted into a bank of complementary frozen feature extractors, preserving the source function but increasing downstream linear accessibility?

Based on Huang et al., *Traversing the Solution Space of Neural Networks with Hessian Null Space Continuation* (2026), [arXiv:2609.38081](https://arxiv.org/abs/2609.38081). Section 4 and Appendix G.10 establish representational diversity; Appendix H establishes task-directed linear readout steerability. Neither establishes task-agnostic ensemble transfer gains.

## Status (round 7, December 2026): negative result for HNC; task-aligned follow-up

The project's answer is negative. HNC works when the anchor discards information that is still recoverable and the steering objective points at it (a controlled latent-factor world, reconstruction objectives), but on real tables and a simulated aircraft cruise-setting task, raw columns, random features, independent ensembles, distillation or a small MLP match or beat it. In a world built to favour it, HNC has no comparative advantage over distillation, an augmented Lagrangian or a frozen adapter at matched drift, and costs 50 to 200 times more compute. The synthesis report's section ["Where the research stands after round 6"](results/synthesis/REPORT.md), is the write-up, including why label-free walks fail and where HNC could still matter.

- **Round 7 (task-aligned representation learning).** After HNC, round 7 asked whether shaping a probe prior or an adapter around a distribution of related tasks helps few-label transfer. Supervised transfer from related auxiliary tasks helps a lot (R6 world: 0.09 to 0.44 R² at 16 labels with a task-covariance prior), but the prior is effectively stacking of the auxiliary predictions ([T1/T4](results/r7_task_prior/REPORT.md)). On real tables held-out related columns help on 3 of 4 tables, the prior adds nothing over stacking, and gradient boosting on raw columns predicts the auxiliary columns at least as well as the SSL anchor ([T6](results/r7_task_prior_tables/REPORT.md)). An episodic adapter beats the frozen bottleneck but loses to the auxiliary readouts ([T2](results/r7_episodic/REPORT.md)); residual-prediction banks are negative ([T3](results/r7_residual_banks/REPORT.md)); label-free pseudo-task priors give no gain, and a true-factor ceiling shows factor discovery is the blocker ([T5](results/r7_pseudo_prior/REPORT.md)). Summary: the first section of the [synthesis report](results/synthesis/REPORT.md).

- **Rounds 4 to 6.** Few-label readout steering overfits ([R4](results/r4_fewlabel_steering/REPORT.md)); reconstruction objectives beat random directions in the latent-factor world but tie everything on real tables ([R4](results/r4_labelfree_objectives/REPORT.md)); nonlinear probes find no value in members ([R4](results/r4_nonlinear_probes/REPORT.md)); strong anchors discard almost nothing that raw or random features do not restore ([R5](results/r5_anchor_discards/REPORT.md)); aircraft cruise test ([report](results/aircraft_cruise/REPORT.md)); novelty alignment explains the K4 step-25 peak ([report](results/novelty_alignment/REPORT.md)); null-space tangent features ([R6](results/r6_tangent_features/REPORT.md)); favourable latent-reuse world ([R6](results/r6_latent_reuse/REPORT.md)).

- **Round 3b (K1 to K5).** The affine-equivalence argument holds: at the round 1 and 2 settings 88 to 96 % of near-null-space motion in the embedding is affine in the anchor, and novelty steering escapes only by collapsing a head direction that carries no probe information ([K1](results/k1_projection_audit/REPORT.md)). Real freedom needs fewer preserved outputs than probed dimensions; a wide residual encoder with a narrow SSL output provides it, and wide VIME is now the best anchor (beats raw linear on 5 of 5 tables, though an untrained encoder of the same architecture beats raw on 4 of 5), but no steered bank beats an independent ensemble or a drift-matched random walk at any layer ([K3](results/k3_ssl_anchors/REPORT.md)). Long walks with drift-only acceptance move further from the anchor than independent anchors are, at near-preserved function, but probe gain peaks near step 25 ([K4](results/k4_long_walks/REPORT.md)). Readout steering with target labels reproduces the paper's Appendix H effect in a controlled latent-factor world (held-out R² 0.52 to 0.93), but surfaces information the anchor's earlier layers already hold, and label-free banks tie random banks ([K2](results/k2_latent_factors/REPORT.md)). An anchor-centred two-penalty readout fixes low-label probe losses on drifted banks, but gives low-label gains only on synthetic ([K5](results/k5_anchor_prior_probes/REPORT.md)). The planned 10-table K3 sweep was skipped.

Rounds 1 and 2 in brief: eight experiments (E1 to E5, F1 to F3). The cross-experiment synthesis is [results/synthesis/REPORT.md](results/synthesis/REPORT.md), with generated comparison tables in [results/synthesis/tables.md](results/synthesis/tables.md). In short:

- **H1 (low-label gain): not supported.** No HNC bank beats the anchor or an independent ensemble at 16 to 128 labels. The only gain is on the synthetic task with full labels, where a single wider anchor does as well. HNC members are not cheaper than independent pretraining at this model size ([E1](results/e1_h1_sweep/REPORT.md), [E3](results/e3_benchmark/REPORT.md)).
- **H2 (objective matters): partly supported**, only for synthetic data with full labels: logdet ≥ residual > CKA > random. The ordering disappears at 64 labels, and breast-cancer cannot separate methods ([E2](results/e2_h2_pareto/REPORT.md)).
- **H3 (pseudo-task steering): not supported** ([E5](results/e5_h3_structured/REPORT.md)).
- **Solver:** relative damping and Jacobi preconditioning do not help; the default 12 CG steps leave the projection unsolved ([E4](results/e4_solver/REPORT.md)).

- **Round 2:** a duplication-invariant tuned probe is now the default and removes every breast-cancer gain ([F2](results/f2_protocol/REPORT.md)); the CG-steps conflict is explained by whether the tolerance binds, and `cg_steps=50` is recommended ([F1](results/f1_cg_regimes/REPORT.md)); a stronger anchor makes HNC beat the anchor on up to 6 of 10 tables at full labels, but never a single wider anchor, and it still trails raw linear on most tables ([F3](results/f3_strong_anchor/REPORT.md)). The synthesis report has a "Round 2 update" section. See [EXPERIMENTS.md](EXPERIMENTS.md) for the hypotheses and their status.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
python -m hnc_repr.tabular --members 2 --steps 10 --objective residual --out runs/synthetic.json
```

On a CPU-only machine the install pulls a large torch wheel from PyPI and takes a few minutes. `matplotlib` (for the E2 plots) is in the `dev` extra.

## Primary experiment: tabular self-supervised learning

Train a VIME-inspired MLP to reconstruct corrupted numeric cells and predict the corruption mask. HNC preserves its reconstruction outputs and mask logits on clean and corrupted rows while steering clean-row embeddings to complement the existing ensemble. Freeze all variants and concatenate embeddings for a logistic probe. No downstream labels are used during pretraining or continuation.

```sh
python -m hnc_repr.tabular --dataset breast-cancer --members 2 --steps 10 --objective cka --out runs/bc.json
python -m hnc_repr.tabular --dataset csv --csv table.csv --target label --out runs/table.json
```

The CSV adapter supports numeric columns, missing values and classification targets; mixed-type tables go through the manifest loader below. Each table trains a new anchor; this is within-table SSL, not cross-table foundation-model pretraining. Separate row partitions for SSL (40%), steering (20%, capped by `--steering-size`), source holdout (10%), probe training (15%) and probe testing (15%). Median imputation, standardisation and missing indicators are fitted on the SSL partition. Independent encoders see the same SSL rows. Probe scaling and PCA are fitted only on the probe training partition. The report includes raw linear, anchor, HNC, independently pretrained and dimension-matched ensembles, incremental gains, teacher drift and SSL performance on held-out rows. A `.pt` file contains the anchor, deltas, split indices and configuration; it does not yet package preprocessing for deployment. The CLI probe uses a fixed C (`--probe-c`, default 1), which is affected by the duplicated-block artefact described below; use `hnc_repr.evaluation.tuned_probe` for comparisons. Random row splits are inappropriate for temporal or grouped data without an adapter.

The original synthetic supervised experiment remains available as `python -m hnc_repr.toy`. Vision is a secondary experiment; install the optional `vision` dependency before running it.

## Datasets and split manifests

Eight benchmark tables (wine, digits, diabetes, adult, penguins, abalone, california-housing, diamonds; four with categorical columns, four regression) load through frozen manifests in `data/manifests/<name>.json`. Each manifest pins the source (a raw GitHub URL at a fixed commit, or a scikit-learn bundled loader), sha256 checksums of the source, target and split permutations for seeds 0 to 4, the schema, excluded columns and the licence. Loading checks every checksum and fails loudly on a mismatch. `hnc_repr.datasets.encode` fits imputation, scaling and one-hot encoding on the pretraining partition only. Details are in [results/e3_benchmark/REPORT.md](results/e3_benchmark/REPORT.md).

```sh
python -m hnc_repr.datasets list        # available manifests
python -m hnc_repr.datasets verify      # re-check every checksum
python -m hnc_repr.datasets build NAME  # (re)build a manifest from a spec in hnc_repr/datasets.py
```

Source files are cached in `~/.cache/hnc-repr` (override with `HNC_DATA_CACHE`). `.gitignore` ignores `/data/*` except `data/manifests/`, and `/runs/`; committed results live under `results/`.

## Running the experiments

Each driver writes to `results/<id>/` and its report gives the exact commands and wall times. All run on CPU.

| id | question | driver | report |
|---|---|---|---|
| E1 | H1 low-label sweep, tuned probes | `python -m hnc_repr.experiments.h1_sweep --workers 4`, then `python -m hnc_repr.experiments.h1_report results/e1_h1_sweep` | [REPORT](results/e1_h1_sweep/REPORT.md) |
| E2 | H2 drift-versus-gain Pareto fronts and baselines | `python -m hnc_repr.experiments.h2_pareto run --out results/e2_h2_pareto --workers 4`, then `... combine --out results/e2_h2_pareto` | [REPORT](results/e2_h2_pareto/REPORT.md) |
| E3 | mixed-type benchmark pilot | `python -m hnc_repr.experiments.run_benchmark --seeds 0 1 2 3 4 --jobs 4` (`--summarise` to rebuild the table) | [REPORT](results/e3_benchmark/REPORT.md) |
| E4 | solver diagnostics and damping | `python -m hnc_repr.experiments.solver_bench --workers 4 --out results/e4_solver/raw_w64`, then `python -m hnc_repr.experiments.solver_report results/e4_solver/raw_w64 --out results/e4_solver/tables_w64.md` | [REPORT](results/e4_solver/REPORT.md) |
| E5 | H3 masked-column pseudo-task steering | `python -m hnc_repr.experiments.h3_pseudotask --out results/e5_h3_structured/main --seeds 0 1 2 3 4 5 6 7 8 9 --tolerances 1e-4 1e-3` | [REPORT](results/e5_h3_structured/REPORT.md) |
| F1 | CG-steps regime map at matched drift | `OMP_NUM_THREADS=1 python -m hnc_repr.experiments.cg_regimes run --out results/f1_cg_regimes --workers 4`, then `... analyze --out results/f1_cg_regimes` | [REPORT](results/f1_cg_regimes/REPORT.md) |
| F2 | evaluation protocol v2 (probe, controls, novelty) | `OMP_NUM_THREADS=1 python -m hnc_repr.experiments.protocol_v2 run --out results/f2_protocol --workers 4`, then `... analyze --out results/f2_protocol` | [REPORT](results/f2_protocol/REPORT.md) |
| F3 | stronger anchor and fair HNC retest | `python -m hnc_repr.experiments.strong_anchor stage1 --workers 4`, then `select`, `reprobe`, `stage2 --workers 4`, `analyze` | [REPORT](results/f3_strong_anchor/REPORT.md) |
| K1 | exact projection and representation-freedom audit | `python -m hnc_repr.experiments.projection_audit small`, then `strong`, `analyze`; tables from `python -m hnc_repr.experiments.projection_audit_report` | [REPORT](results/k1_projection_audit/REPORT.md) |
| K2 | controlled latent-factor positive test | `python -m hnc_repr.experiments.latent_factors anchors`, then `walks`, `probe`, `analyze` (resumable; weights in `runs/k2`) | [REPORT](results/k2_latent_factors/REPORT.md) |
| K3 | wide residual SSL anchors and per-layer banks | `python -m hnc_repr.experiments.ssl_anchors stage1`, then `select`, `analyze1`, `stage2`, `analyze2` | [REPORT](results/k3_ssl_anchors/REPORT.md) |
| K4 | long walks with paper-style acceptance | `python -m hnc_repr.experiments.long_walks prepare`, then `calibrate`, `walks`, `analyze` | [REPORT](results/k4_long_walks/REPORT.md) |
| K5 | anchor-centred readouts for low labels | `python -m hnc_repr.experiments.anchor_prior_probes run`, then `analyze` | [REPORT](results/k5_anchor_prior_probes/REPORT.md) |
| L1 | tabular versus image loss-landscape geometry (spectrum, null space, affine audit, mode connectivity, walks) | `python -m hnc_repr.experiments.landscape_compare train --workers 4`, then `spectrum`, `connect`, `walks`, `report` | [REPORT](results/l1_landscape/REPORT.md) |
| synthesis | cross-experiment tables (no training) | `python -m hnc_repr.experiments.synthesis` | [REPORT](results/synthesis/REPORT.md) |

Supporting modules: `hnc_repr/ssl_anchors.py` (wide residual encoder with VIME, VICReg, Barlow Twins, SCARF or untrained heads, taps after every block; K3), `hnc_repr/walks.py` (`run_walk`, `WalkConfig`, walk diagnostics; K4), `hnc_repr/projection_audit.py` (`representation_freedom_report`, the standard walk diagnostics; K1), `hnc_repr/latent_factors.py` (latent-factor world and anchors; K2), `hnc_repr/readouts.py` (anchor-centred readouts, `two_penalty`; K5), `hnc_repr/controls.py` (standard control set, including drift-matchable `random_bank` and `noisy_copies`), `hnc_repr/novelty.py` (novelty on rows disjoint from steering), `hnc_repr/pretraining.py` (`pretrain_strong`), `hnc_repr/evaluation.py` (nested-tuned probes `tuned_probe`, class-covering label draws `sample_label_budget`), `hnc_repr/baselines.py` (perturb-then-restore, diversity-regularised distillation), `hnc_repr/structured_objectives.py` (masked-column pseudo-task objective; not wired into the `tabular` CLI), `hnc_repr/datasets.py` (manifests and loader).

## Known pitfalls (read before comparing banks)

- **Duplicated-block probe artefact.** `probes.probe` standardises each block, divides it by √(block width) and fits one logistic regression with fixed C = 1. Concatenating exact copies of the anchor then weakens the effective L2 penalty, which alone gives +1.1 to +1.7 points on breast-cancer, as much as every HNC method ([E2](results/e2_h2_pareto/REPORT.md), [E5](results/e5_h3_structured/REPORT.md)). The same probe can also hide full-label gains that a tuned probe finds on synthetic ([synthesis](results/synthesis/REPORT.md), tables T1 and T4). Fixed by F2: `probes.probe` and `evaluation.tuned_probe` now default to total-variance scaling with nested-tuned C, which is exactly duplication-invariant ([F2](results/f2_protocol/REPORT.md)). Always include the standard controls (`hnc_repr.controls`): anchor alone, raw linear, raw + anchor, duplicated anchor (m + 1 copies), an independent ensemble of the same size, a single wider anchor with matching embedding dimension, and a random-direction bank of the same size (a tuned probe gives random endpoints about +4 points on synthetic at full labels).
- **In-sample novelty overstates.** Residual novelty measured on the steering rows exceeds novelty on disjoint rows by 1.2 to 1.9 times for novelty-seeking objectives (residual, logdet, distillation), and by up to 3 times on breast-cancer hold-out rows. Always report novelty on rows disjoint from steering ([E2](results/e2_h2_pareto/REPORT.md)). High novelty does not imply probe value.
- **Weak anchor.** After 300 pretraining steps the anchor's mask head predicts at the majority-class rate (about 0.69 to 0.70 held-out accuracy), and a raw linear probe beats the anchor on 6 of 8 benchmark tables ([E3](results/e3_benchmark/REPORT.md)). Pretraining takes about 0.4 s, so cost comparisons with independent ensembles are not meaningful yet (F3).
- **Small test splits.** Breast-cancer's probe-test split is 86 rows (one row is 1.2 points). Use E2's design (probe-train plus probe-test pooled, 10 stratified 50/50 resplits per seed) and paired differences across at least 5 seeds.
- **Default steps barely move endpoints.** With step 0.1 and 10 steps, held-out teacher MSE is about 2e-4 to 2e-3 and novelty about 1%. Step 0.2 with 40 steps reaches a regime where objectives separate. Tolerance rarely binds; drift is set mostly by step size times steps ([E2](results/e2_h2_pareto/REPORT.md)).

## Solver diagnostics and the CG caveat

Round 3b additions: `continuation_step` accepts `accept='drift'` (the paper's drift-only acceptance; use it for walks over about 50 steps, since the default objective rule stalled 13 of 24 long walks in [K4](results/k4_long_walks/REPORT.md)), and `projection='exact'` (dense Gauss–Newton matrix, up to about 2e4 parameters) or `projection='woodbury'` for exact projections, with `gauss_newton_matrix`, `exact_soft_project`, `output_kernel` and `woodbury_soft_project` ([K1](results/k1_projection_audit/REPORT.md)). Defaults are unchanged. CG 50 at damping 1e-3 is accurate near the anchor but not after 20 to 40 loose steps; use damping 1e-2 with CG 50, or CG 200. Walk outcomes did not differ between CG 50 and an exact solve in any cell tested. Wide VIME on california-housing needs damping 0.1. Random-direction controls need about 10 times the steered step size, with drift-based stopping, to reach matched drift. Report affine R² and kernel R² against the anchor for every walk: CKA alone overstates novelty.

`core.continuation_step(..., diagnostics=True)` adds CG iterations and final relative residual (`cg_relative_residual`), restoration iterations, backtracking, the cosine between the raw gradient and the projected step, damping, and per-phase timing to its info dict. Optional arguments add relative damping from a power-iteration estimate of the top Gauss–Newton eigenvalue (`relative_damping`) and Jacobi preconditioning (`precondition`). With default arguments the original code path runs unchanged ([E4](results/e4_solver/REPORT.md)).

What is settled: relative damping is no better than fixed damping 1e-3 (the top eigenvalue is 1.5 to 3.6 here), and Jacobi preconditioning does not help. With the default 12 CG steps the damped projection is not solved (relative residual about 1), and restoration takes most of the solver time.

Resolved by F1 ([report](results/f1_cg_regimes/REPORT.md)): when the tolerance binds, CG 50 lets steps pass at full size, so drift and novelty rise; when it does not, CG 50 drifts less and carries less novelty. At matched drift CG 50 gives slightly lower probe gain than CG 12 on synthetic, because CG 12 leaves drift-visible directions in. Use `cg_steps=50` for null-space steering and compare settings at matched drift. With the F3 strong anchor, CG 50 still does not converge on abalone, california-housing and diamonds (relative residual 2.4 to 3.4).

Round 1 history: E4 found that 50 CG steps raise held-out novelty by 25 to 40% at tolerance 1e-4, while E2 found that 50 CG steps lowered drift and probe gain at tolerance 1e-2. The committed data line up with a tolerance-dependent sign (synthesis table T8), which F1 confirmed. Pass `diagnostics=True`, log `cg_relative_residual` (above about 0.3 means an unconverged projection), and state the CG setting with every result. The `tabular` CLI default stays at `--cg-steps 12`.

## Vision pilot (experimental; not run)

```sh
python -m hnc_repr.vision --objective cka --members 1 --steps 3 --steering-size 32 --out runs/cka.json
```

Downloads torchvision ViT-B/16 and CIFAR-100. Mutable parameters are limited to the final block, final layer norm and head. The full ImageNet-pretrained anchor is retained. CIFAR-100 train examples for steering, held-out source agreement, and supervised probe training are disjoint; official test examples are used only for evaluation. The script saves a JSON report and parameter deltas. Use GPU if available; the functional JVP/VJP can be expensive or require attention backend changes. The 32-image default is a smoke-test setting, not adequate for conclusions or rank-based novelty. Increase steering coverage substantially and evaluate source accuracy on held-out ImageNet before drawing conclusions.

## Method

For teacher logits f_0 and current weights theta, preserve L = mean((f_theta-f_0)^2)/2. Approximate curvature with H = J^T J / n_outputs (exact at zero residual). Use matrix-free CG to solve (I + H/mu)d = grad(phi). Normalise d, step, restore via backtracked gradient descent, accept only if teacher drift is within tolerance and the steering objective has not decreased. Recompute curvature at each step. First step random to break symmetry. This uses fixed damping by default rather than the paper's relative spectral cutoff, unpreconditioned CG, and a Gauss–Newton approximation rather than the exact Hessian. It is not a faithful reproduction.

Objectives: negative mean linear CKA to existing members; regularised residual fraction; trace-normalised kernel logdet gain; random soft-projected walk; and, in `structured_objectives.py`, a cross-fitted masked-column pseudo-task objective. Residual and logdet are in-sample proxies, can reward nuisance or noise, and need independent evaluation sets. For low-label probes, fit normalisation and PCA only on training data, and tune regularisation with nested validation (`evaluation.tuned_probe`).

See the [experiment plan](EXPERIMENTS.md).
