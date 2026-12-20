# L1: is the tabular loss landscape unlike the one the HNC paper describes?

**Question (Matt, 2026-12-20).** Does HNC fail on our tabular tasks because the optimisation landscape around a tabular encoder is unlike the landscape Huang et al. (2026) describe?

**Answer: no.** On every geometric property the paper relies on, our tabular encoders look like the paper's description, and they look the same as small image models trained on sklearn digits. The paper's assumptions hold for those image models too. All three kinds of model have:

- a few large curvature directions and a broad near-zero bulk;
- a large effective null space;
- seed solutions joined by low-loss curved paths;
- function-preserving walks whose CKA to the anchor falls below that of an independently trained seed after a few per cent of weight movement.

If anything, the tabular models have more freedom than the image CNN. The CNN is the hardest model to change in a way a linear probe can see. So the landscape is not why HNC fails here. What fails is what the freedom does to the probed representation. Under CKA-style steering, all of the change is an affine reshuffle, in images as much as in tables. Earlier rounds showed that the part that is not affine carries no task information on real tables.

## What the paper claims (the parts this tests)

From the paper's PDF (arXiv:2609.38081v1), read through a web fetch. Section numbers are the paper's.

1. Section 2.1: at a trained network the Hessian (equal to the Gauss-Newton matrix G at the anchor, Appendix B) has "a few large eigenvalues and many near-zero eigenvalues". The approximate null space "often spans a substantial fraction of the parameter dimensions". For the 3BFF RNN (P = 4,611) the participation ratio is about 23.
2. Section 6: a direction counts as flat when lambda <= mu_rel * lambda_1, with mu_rel = 1e-6 for the CNN study (range 1e-7 to 1e-3 elsewhere). The effective null fraction grows with width, shrinks with the number of classes, and stays large even for the smallest network on the hardest task.
3. Section 1: many solutions are mode-connected along low-loss paths (Garipov et al. 2018; Draxler et al. 2018).
4. Section 4: on ViT-S, a walk that changes the weights by only 1.3 % of their norm leaves the representation less similar to the anchor (by CKA) than any independently trained vision model.

## Design

Ten models, each trained twice (seeds 0 and 1). The design varies one factor at a time. Every model exposes a 16-dimensional representation, the layer the project probes.

| factor | levels |
|---|---|
| data | tables (california-housing, 14 encoded columns; adult, 99 columns) or images (sklearn digits, 8x8, through its frozen manifest) |
| objective | VIME-style SSL (reconstruct and detect corrupted cells, corruption 0.3; preserved output = 2 x columns values per row on clean and corrupted copies) or supervised (cross-entropy or MSE; preserved output = the logits) |
| architecture | the project's anchor MLP (`c -> 64 -> 64 -> 16`, linear heads); the F3 strong anchor (width 256, MLP heads, `pretrain_strong`, up to 10,000 steps); a small CNN (two 3x3 conv layers with 8 and 16 channels, 2x2 average pooling, linear to 16; digits only) |

Test-set sanity checks: the supervised digits MLP and CNN both reach 96.3 % accuracy; supervised california R² 0.77; adult accuracy 0.82. As in earlier rounds, the small VIME anchors' mask heads sit at the majority rate.

Measurements, all in float64 and computed by the same code for every model:

- **Spectrum (Table 1).** The exact Gauss-Newton spectrum of the preserved output on 256 preserved rows from the steering partition (VIME: 128 clean rows and their corrupted copies). It comes from dense G when P <= N and from the output kernel J Jᵀ otherwise. The **adult strong anchor uses 64 rows** (32 clean and 32 corrupted) so the kernel fits in memory, which inflates its null fraction. The table reports the null fraction 1 - rank(mu)/P at mu_rel = 1e-3, 1e-6 and 1e-7, and the participation ratio (Σλ)²/Σλ².
- **Affine audit of null directions (Table 2).** 64 random unit directions, each projected exactly onto the null space at the cutoff, pushed through the representation Jacobian on 256 held-out rows (dZ = J_z v). The table compares representation motion per unit weight step with unconstrained random directions. It also gives the share of dZ energy that is *not* an affine function of the anchor representation, which is the only part a linear probe can see as new.
- **Mode connectivity (Table 3).** Training-loss barriers between the two seeds, along the straight line and along a quadratic Bezier curve whose midpoint is trained for 1,500 Adam steps. Barriers are relative to (untrained loss - endpoint loss), so 1 means "as bad as an untrained net". The table also gives the seed-to-seed CKA and affine R² of the representation: the paper's yardstick.
- **Walks (Table 4).** Function-preserving walks from seed 0 with drift-only acceptance (`continuation_step`, `accept='drift'`, CG 50, relative damping 1e-4). Each walk is 150 steps of 0.2 % of the weight norm, with tolerance output R² >= 0.995 on the preserved rows. Three walk types: random directions (the paper's undirected walk), steering away from the anchor by linear CKA (the paper's kind of steering), and steering towards representation that is not linearly predictable from the anchor (`residual_novelty`, the kind a probe can use).

## Results

Full tables: [tables.md](tables.md). Raw JSON is in `spectrum/`, `connect/` and `walks/`.

### 1. Spectrum and null space: same shape everywhere, larger null spaces for tables

| model | P | N / P | participation ratio | null fraction at 1e-6 |
|---|---|---|---|---|
| digits sup CNN | 5,530 | 0.46 | 38 | 0.66 |
| digits sup MLP | 9,530 | 0.27 | 78 | 0.76 |
| digits VIME CNN | 7,536 | 4.35 | 158 | 0.26 |
| digits VIME MLP | 11,536 | 2.84 | 282 | 0.48 |
| california VIME MLP | 6,636 | 1.08 | 71 | 0.63 |
| california VIME strong | 89,644 | 0.08 | 34 | 0.95 |
| california sup MLP | 6,177 | 0.04 | 8 | 0.96 |
| adult VIME MLP | 14,966 | 3.39 | 196 | 0.58 |
| adult VIME strong (64 rows) | 155,094 | 0.08 | 580 | 0.92 |
| adult sup MLP | 11,634 | 0.04 | 8 | 0.98 |

Every model has the paper's spectral shape. The participation ratio is 8 to 580 against thousands to hundreds of thousands of parameters, and 26 to 98 % of directions are flat at the paper's cutoff. What sets the null fraction is the number of preserved outputs per row, as the paper's "shrinks with the number of classes" says. VIME preserves 2 x columns values per row (28 to 198), so it has the smallest null spaces. Supervised tabular models preserve 1 or 2 logits per row and have the largest. **Image versus table makes no difference at matched objective:** the digits VIME models (0.26 and 0.48) sit next to the tabular VIME models (0.58 and 0.63). The digits classifiers (0.66 and 0.76) sit below the tabular classifiers (0.96 and 0.98), because 10 logits pin more than 1 or 2. The strong tabular anchors have 92 to 95 % null fractions.

### 2. Null directions move the representation, but almost entirely affinely, in images too

At mu = 1e-6, a unit null-space step moves the 16-d representation 11 to 69 % as much as an unconstrained step. The share of that motion that is not affine in the anchor is:

- 0.5 to 22 % for the small MLPs, tabular or digits;
- 2.6 to 4.0 % for the two digits CNNs;
- 24 % (california) and 51 % (adult) for the strong tabular anchors, whose MLP heads allow nonlinear reparameterisation, as K1 found.

The image CNN, the model where the paper's assumptions should hold best, has some of the *least* probe-visible freedom in the zoo. Relaxing the cutoff to 1e-3 raises the non-affine share for the small VIME models (to 7 to 32 %), but these directions are no longer function-preserving at the paper's standard.

### 3. Mode connectivity: everything is connected by curves

Every model has a large straight-line barrier (0.24 to 0.87 of the untrained loss gap, with no permutation alignment). Every model has a near-zero Bezier barrier: 0.000 to 0.073, with tabular and image models in the same range (digits sup CNN 0.006, adult VIME MLP 0.006, california VIME strong 0.073, digits VIME CNN 0.072). So the "connected solution set" premise holds for tables as much as for images.

### 4. Walks: the paper's representational divergence happens in tables too, and is affine in images too

- **Random null walks** reach about 2.4 % weight change after 150 steps and change nothing: CKA and affine R² are 1.000 for every model.
- **CKA-steered walks** push CKA below the seed-to-seed CKA after **1.8 to 7.7 % of weight-norm movement**. The exception is the digits MLP classifier at 14.5 %, whose two seeds are unusually dissimilar (CKA 0.74). The tabular anchors are among the fastest: california VIME MLP 1.8 %, california VIME strong 1.8 %, adult VIME strong 3.6 %, against 5.7 % for the digits CNNs. This is the paper's Section 4 effect (1.3 % on ViT-S) at about the same scale. But affine R² to the anchor stays at **0.98 or more for seven of the eight small models**. The exception is the california regressor at 0.90. The digits supervised CNN reaches CKA 0.71 at affine R² **1.000** with 99.4 % argmax agreement. The divergence the paper measures with CKA is, at this scale, a linear re-encoding of the same features. Only the strong tabular anchors (affine R² 0.85) move off that.
- **Residual-steered walks**, which ask for probe-visible novelty, do get non-affine change at held-out output R² of 0.97 or more. Affine R² falls to 0.42 (california VIME MLP), 0.57 (california VIME strong), 0.61 (california regressor), 0.68 (adult classifier), 0.75 (digits VIME MLP), 0.87 to 0.91 (digits CNNs) and 0.89 (adult VIME strong). Two walks barely left the anchor: digits MLP classifier at 0.96 and adult VIME MLP at 0.995. Tables give at least as much non-affine freedom as images, usually more.
- No walk was limited by the drift tolerance: all 150 steps were accepted in all 30 walks. Held-out output R² stays at 0.99 or more, except for the strong anchors (0.94 to 0.97), whose 256 preserved rows pin a 90k to 155k-parameter model less tightly off-sample.

## How this relates to the paper and to earlier rounds

- The paper's landscape premises (flat bulk, large null space, mode connectivity, cheap divergence from the anchor) all hold for our tabular encoders. HNC's failure here cannot be blamed on a different kind of landscape.
- The paper's evidence for diversity is CKA-based. In this zoo, CKA divergence under null-space steering is almost entirely affine, in the image CNN as much as in tables. This is the K1 and K4 finding ("CKA alone overstates novelty"), and it is not a tabular quirk. A linear probe cannot use it.
- Non-affine freedom does exist when it is asked for (residual steering), and it is at least as plentiful in tables. Rounds 4 to 6 showed what it is worth on real tables: it ties random and independent banks and loses to raw columns, because it is not aligned with labels (novelty alignment) and the anchors discard little that raw columns lack (R5). The bottleneck is task relevance of the freedom, not the amount of freedom.

## Limitations

- The images are 8x8 digits with a 5.5k to 7.5k-parameter CNN, not ViT-S on ImageNet (download.pytorch.org is blocked and the container is CPU only). The result says that tables are not geometrically worse than small images. It does not rule out large pretrained vision models behaving differently.
- Only the 16-d representation the project probes is audited. The paper's mechanistic claims concern internal layers. K3 measured internal taps of wide encoders and found them 91 to 99 % affine after 20 walk steps.
- Spectra and walks use seed 0 only. Mode connectivity uses one pair of seeds. The adult strong spectrum uses 64 preserved rows instead of 256.
- The walks use a fixed budget (150 steps of 0.2 % of the weight norm) and never hit the tolerance, so "how far before drift" is a lower bound: more than 7 to 29 % of the weight norm in every model.
- Task usefulness is not re-measured here; for that, see the earlier rounds.

## Reproduce

About 45 minutes on 4 CPU cores (training 3 minutes, spectra 20 minutes, connectivity 5 minutes, walks 20 minutes; CNN and strong-anchor walks dominate).

```sh
python -m hnc_repr.experiments.landscape_compare train --workers 4
python -m hnc_repr.experiments.landscape_compare spectrum            # 4 BLAS threads, sequential
python -m hnc_repr.experiments.landscape_compare connect --workers 4
python -m hnc_repr.experiments.landscape_compare walks --workers 4
python -m hnc_repr.experiments.landscape_compare report              # writes tables.md
```

Code: `hnc_repr/landscape.py` (model zoo, exact spectrum and null projector, tangent audit, Bezier connectivity, walks) and `hnc_repr/experiments/landscape_compare.py` (driver). Tests: `tests/test_landscape.py`.
