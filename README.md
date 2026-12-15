# hnc-repr

Research prototype: **null-space representation expansion for tabular linear probes**.

Can one pretrained encoder be converted into a bank of complementary frozen feature extractors, preserving the source function but increasing downstream linear accessibility?

Based on Huang et al., *Traversing the Solution Space of Neural Networks with Hessian Null Space Continuation* (2026), [arXiv:2609.38081](https://arxiv.org/abs/2609.38081). Section 4 and Appendix G.10 establish representational diversity; Appendix H establishes task-directed linear readout steerability. Neither establishes task-agnostic ensemble transfer gains.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
python -m hnc_repr.tabular --members 2 --steps 10 --objective residual --out runs/synthetic.json
```

## Primary experiment: tabular self-supervised learning

Train a VIME-inspired MLP to reconstruct corrupted numeric cells and predict the corruption mask. HNC preserves its reconstruction outputs and mask logits on clean and corrupted rows while steering clean-row embeddings to complement the existing ensemble. Freeze all variants and concatenate embeddings for a logistic probe. No downstream labels are used during pretraining or continuation.

```sh
python -m hnc_repr.tabular --dataset breast-cancer --members 2 --steps 10 --objective cka --out runs/bc.json
python -m hnc_repr.tabular --dataset csv --csv table.csv --target label --out runs/table.json
```

The CSV adapter currently supports numeric columns, missing values and classification targets. Each table trains a new anchor; this is within-table SSL, not cross-table foundation-model pretraining. Separate row partitions for SSL (40%), steering (20%, capped by `--steering-size`), source holdout (10%), probe training (15%) and probe testing (15%). Median imputation, standardisation and missing indicators are fitted on the SSL partition. Independent encoders see the same SSL rows. Probe scaling and PCA are fitted only on the probe training partition. The report includes raw linear, anchor, HNC, independently pretrained and dimension-matched ensembles, incremental gains, teacher drift and SSL performance on held-out rows. A `.pt` file contains the anchor, deltas, split indices and configuration; it does not yet package preprocessing for deployment. The probe C is fixed per run, not tuned; use nested training-only validation in confirmatory experiments. Random row splits are inappropriate for temporal or grouped data without an adapter.

The original synthetic supervised experiment remains available as `python -m hnc_repr.toy`. Vision is a secondary experiment; install the optional `vision` dependency before running it.

## Vision pilot (experimental; not run)

```sh
python -m hnc_repr.vision --objective cka --members 1 --steps 3 --steering-size 32 --out runs/cka.json
```

Downloads torchvision ViT-B/16 and CIFAR-100. Mutable parameters are limited to the final block, final layer norm and head. The full ImageNet-pretrained anchor is retained. CIFAR-100 train examples for steering, held-out source agreement, and supervised probe training are disjoint; official test examples are used only for evaluation. The script saves a JSON report and parameter deltas. Use GPU if available; the functional JVP/VJP can be expensive or require attention backend changes. The 32-image default is a smoke-test setting, not adequate for conclusions or rank-based novelty. Increase steering coverage substantially and evaluate source accuracy on held-out ImageNet before drawing conclusions.

## Method

For teacher logits f_0 and current weights theta, preserve L = mean((f_theta-f_0)^2)/2. Approximate curvature with H = J^T J / n_outputs (exact at zero residual). Use matrix-free CG to solve (I + H/mu)d = grad(phi). Normalise d, step, restore via backtracked gradient descent, accept only if teacher drift is within tolerance and the steering objective has not decreased. Recompute curvature at each step. First step random to break symmetry. This uses fixed damping rather than the paper's relative spectral cutoff, unpreconditioned CG, and a Gauss–Newton approximation rather than the exact Hessian. It is not a faithful reproduction.

Objectives: negative mean linear CKA to existing members; regularised residual fraction; trace-normalised kernel logdet gain; random soft-projected walk. Residual and logdet are in-sample proxies, can reward nuisance or noise, and need larger independent evaluation sets. For low-label probes, fit normalisation and PCA only on training data. Use nested validation to tune regularisation before publishing comparisons.

See [experiment plan](EXPERIMENTS.md).
