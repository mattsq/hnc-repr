# K2: controlled latent-factor positive test

Brief: `plans/round3b-briefs.md`, K2. Code: `hnc_repr/latent_factors.py`, driver `hnc_repr/experiments/latent_factors.py`, tests `tests/test_latent_factors.py`. Generated tables: `tables.md`; all numbers: `summary.json`.

## Question

Can HNC reproduce the source paper's core phenomenon in tabular data, in a world where we know which information exists? The anchor is trained on a source task that needs one latent factor, its preserved output is low-rank (4 source logits) against a wide representation (64), and we ask whether continuation (Q1) moves representations further than independent training while preserving the source function, (Q2) improves a linear readout of a chosen other factor when steered towards it, (Q3) improves one factor while worsening another, (Q4) recovers several factors under unsupervised steering, and (Q5) beats an independent ensemble as a bank. A VIME-style reconstruction anchor on the same backbone is the restrictive control.

## Short answer

**Yes, for the supervised anchor, and strongly for Q2 and Q3.** Steering a 64-dimensional classifier representation towards factor s2 for 10 steps raises its held-out ridge R² from 0.52 to 0.93 at full labels (+41.7 ± 5.8 points) and from −0.03 to 0.91 at 64 labels (+93.7 ± 5.2), while 97 % of held-out source predictions are unchanged and source accuracy stays at 0.888 against 0.894. Steering s2 up and s3 down does both (+39.9 ± 5.9 and −34.0 ± 8.6). This is a tabular replication of the paper's Appendix H readout effect.

**The information is not new to the network.** s2 and s3 are already decodable from the anchor's first hidden layer (R² 0.84 to 0.92) and from its concatenated taps (0.935). Continuation moves that information into the final 64-dimensional representation without changing the source function; the steered member then ties the anchor's concatenated taps at full labels (−0.1 ± 0.5) and beats them at 16 and 64 labels (+31 ± 7, +8 ± 2), and beats raw columns by +2.9 ± 0.9 at full labels.

**Unsupervised steering is weaker and mostly matched by controls.** A 3-member residual bank adds +31, +24, +9 and +23 points (s2, s3, s4, s2·s3) at full labels over the anchor, but a random-direction bank of the same size ties it at full labels; it beats random and independent banks only at 64 labels, with wide intervals. At full labels it ties an independent ensemble of the same size and loses to the 7-member independent ensemble that its wall time would buy.

**With the VIME anchor, the effect weakens sharply** (Q2: +2.1 ± 0.8 at full labels), and residual steering collapses the head (smallest singular value 0.000) and hurts every probe, as K1's scratch audit predicted for linear reconstruction heads. Part of this is a ceiling: the VIME anchor already decodes every factor (s2 R² 0.92).

| | supervised anchor A | VIME anchor B |
|---|---|---|
| Q1 more dissimilar than independent models, function preserved | **partial**: by CKA yes for residual steering (final-tap CKA 0.84 mean, 0.60 for the first member, against 0.94 between independent anchors); by affine R² no for every walk (0.92 to 0.997 against 0.968) | **partial**: CKA falls far below independent (0.43 readout, 0.01 residual, against 0.98) but residual does it through head collapse, an output-invisible coordinate |
| Q2 steered readout improves | **yes**: s2 +41.7 ± 5.8 (full), +93.7 ± 5.2 (64 labels); s3 +35.6 ± 4.7, +86.3 ± 10.3; s4 accuracy +13.9 ± 1.6, +71.8 ± 2.7. All beat a random walk of similar drift | **partial**: s2 +2.1 ± 0.8 (full), +7.2 ± 2.1 (64), +13.3 ± 6.2 (16); other factors lose up to 47 points at 16 labels |
| Q3 selective | **yes**: s2 +39.9 ± 5.9, s3 −34.0 ± 8.6 (full) | not run (brief) |
| Q4 unsupervised recovers several factors | **partial**: residual member alone +16.5 ± 6.5 (s2), +5.9 ± 2.5 (s4) over the anchor, but ties a random walk at full labels; 3-member bank ties a random bank at full labels, beats it at 64 labels on s4 (+21 ± 15) | **no**: residual member alone −6.3 ± 1.2 (s2), −7.4 ± 0.6 (s3) at full labels |
| Q5 bank beats independent ensemble | **partial**: matched count, full labels tie (s2 +2.6 ± 4.3, s3 +1.4 ± 1.2, s4 +1.5 ± 0.9), 64 labels ahead (s2 +34.7 ± 24.2, s3 +26.3 ± 22.7, s4 +24.2 ± 13.7); matched wall time (capped at 7 members), full labels behind (s2 −3.9 ± 4.6, s3 −5.1 ± 2.2) | not run (brief) |

Intervals are 95 % t-intervals over 5 seeds of paired per-seed differences, in points (R² or accuracy × 100). Each seed is a fresh generated world.

## Setup

**World** (`make_world`, one per seed, 20,000 rows): s1, s2, s3 ~ N(0, 1), s4 uniform on 4 levels; code [s1, s2, s3, one-hot(s4) − 0.25] through a fixed random tanh layer (64 units, gain 4) and a random linear map to 32 columns, plus 30 % Gaussian noise, plus 4 pure-noise columns (36 in total). Source task: quartile of s1 (4 classes). Downstream tasks: s1 quartile and s1 (sanity), s2, s3, s4 (4-class), and s2·s3. A 256-256 MLP on raw columns recovers every factor (R² 0.94 to 0.99, s4 accuracy 1.0); a raw linear model gets 0.88 to 0.95 on s1 to s3 and 0.2 on s2·s3. Rows: 14,000 pretraining (steering rows are a subset), 2,000 held-out diagnostics, 4,000 probe pool; all disjoint except steering ⊂ pretraining.

**Anchors** (`TapNet`): 4 GELU layers of 256 with a tap after each, a linear map to a 64-dimensional representation (tap 4, the probed one). A: linear head to the 4 source logits, cross-entropy, 3,000 AdamW steps (held-out source accuracy 0.894, 19 s on one core). B: linear reconstruction and mask heads (VIME-style, 30 % corruption), same backbone and budget. Per seed also: 7 independent A anchors, one independent B anchor, one wider A anchor (representation 256).

**Preserved function.** A: source logits on 1,024 steering rows (4,096 outputs; about 223k parameters). B: both heads on 512 clean plus 512 corrupted steering rows.

**Solver.** `continuation_step` with relative damping 1e-3 (about 0.6 against a top Gauss–Newton eigenvalue near 620; logits have variance about 160), Jacobi-preconditioned CG 50, step 2.0, 6 restoration steps, tolerance 5e-2 on steering drift (mean squared logit error / 2, about 6e-4 of the logit scale). Scouting showed fixed damping 1e-3 leaves the CG residual above 1 (unsolved), and tolerance 1e-3 binds so tightly that steps shrink to 0.008. Mean CG relative residual per walk: 0.04 to 0.14 (A), 0.10 to 0.21 (B), all under the 0.3 rule. Every walk is 100 steps with checkpoints at 10, 25, 50 and 100; every step was accepted.

**Walks** (per seed). A: random (objective None) ×3, readout s2, readout s2 with `accept='objective'`, readout s3, readout s4, select s2 up / s3 down, residual bank ×3, residual with `accept='objective'`, logdet bank ×2. B: random, readout s2, residual bank ×3. Readout steering maximises the two-fold cross-fitted ridge R² of the factor's labels from the standardised representation on the steering rows (labels used on steering rows only). Residual and logdet steer novelty against the anchor and earlier members, as in rounds 1 and 2.

**Probes** (protocol v2): classification `evaluation.tuned_probe`, regression `strong_anchor.tuned_ridge(clip=True)`; 10 resplits of the 4,000-row pool into halves per seed; budgets 16, 64, 256 (nested subsets of the train half, class-covering for classification) and full (2,000).

**Pruned for time** (walks took about 4 hours and probes about 2.5 hours on 4 cores, over the 3-hour guide): no walk steered to s2·s3 (still probed); a 2-member logdet bank; s1-quartile probes only on single-block sets; the anchor's per-tap sets, its concatenated taps and the 7-member independent ensemble on ridge tasks only; the duplicated anchor on ridge tasks only (the logistic probe is exactly duplication-invariant).

## Results

### Anchor A: probe levels (mean over 5 seeds)

| set | s2 l16 | s2 l64 | s2 full | s3 l64 | s3 full | s4 l64 | s4 full | s2·s3 full |
|---|---|---|---|---|---|---|---|---|
| anchor (final tap) | −0.31 | −0.03 | 0.52 | 0.05 | 0.58 | 0.27 | 0.86 | 0.14 |
| anchor tap 0 (first layer) | 0.71 | 0.85 | 0.92 | 0.84 | 0.92 | | | 0.73 |
| anchor taps concatenated | 0.52 | 0.83 | 0.94 | 0.82 | 0.94 | | | 0.76 |
| raw columns | 0.72 | 0.86 | 0.91 | 0.86 | 0.91 | 0.97 | 0.995 | 0.08 |
| untrained random encoder | 0.53 | 0.76 | 0.88 | 0.76 | 0.88 | 0.90 | 0.98 | 0.48 |
| random walk member | −0.28 | 0.16 | 0.67 | 0.14 | 0.65 | 0.40 | 0.90 | 0.17 |
| readout s2 member | **0.83** | **0.91** | **0.93** | 0.11 | 0.59 | 0.27 | 0.84 | 0.22 |
| readout s3 member | −0.31 | −0.02 | 0.53 | **0.91** | **0.94** | 0.26 | 0.85 | 0.20 |
| readout s4 member | −0.33 | −0.10 | 0.49 | −0.07 | 0.46 | **0.99** | **0.997** | 0.12 |
| select s2 up, s3 down | 0.78 | 0.89 | 0.92 | −0.05 | **0.24** | 0.26 | 0.86 | 0.20 |
| residual member | −0.10 | 0.25 | 0.68 | 0.21 | 0.68 | 0.46 | 0.92 | 0.18 |
| anchor + residual ×3 | −0.18 | 0.37 | 0.83 | 0.33 | 0.82 | 0.50 | 0.95 | 0.37 |
| anchor + random ×3 | −0.30 | 0.07 | 0.83 | 0.20 | 0.84 | 0.29 | 0.95 | 0.47 |
| independent ×3 (anchor + 3) | −0.17 | 0.02 | 0.80 | 0.06 | 0.80 | 0.26 | 0.93 | 0.42 |
| independent ×7 | −0.22 | −0.06 | 0.87 | −0.01 | 0.87 | | | 0.53 |
| wider anchor (256) | −0.23 | 0.14 | 0.75 | 0.22 | 0.76 | 0.35 | 0.94 | 0.34 |

The source classifier's final representation discards most of s2, s3 and s2·s3 that its first layer still carries (R² 0.52 against 0.92 for s2). This is the regime the paper's argument needs.

### Q2 and Q3: steered readouts (member alone minus anchor, points)

| walk | target | 16 labels | 64 labels | full | against random walk, full |
|---|---|---|---|---|---|
| readout s2 | s2 | +114.3 ± 23.2 | +93.7 ± 5.2 | +41.7 ± 5.8 | +26.2 ± 4.7 |
| readout s2, `accept='objective'` | s2 | +115.5 ± 25.7 | +94.4 ± 4.9 | +41.7 ± 6.1 | |
| readout s3 | s3 | +107.1 ± 10.2 | +86.3 ± 10.3 | +35.6 ± 4.7 | +28.9 ± 6.6 |
| readout s4 (accuracy) | s4 | +47.4 ± 13.5 | +71.8 ± 2.7 | +13.9 ± 1.6 | |
| select s2 up / s3 down | s2 | +108.8 ± 28.9 | +91.6 ± 4.6 | +39.9 ± 5.9 | |
| select s2 up / s3 down | s3 | −3.0 ± 16.0 | −9.4 ± 10.1 | −34.0 ± 8.6 | |

Readout walks leave non-target factors roughly unchanged (s3 under readout s2: +0.8 ± 8.8 at full labels; s2 under readout s3: +0.8 ± 8.4). The gain is reached by step 10 (s2 +39.4 ± 5.7 full, +90.9 ± 4.1 at 64 labels; `tables.md`, fronts) and barely grows after, while held-out teacher MSE keeps rising (0.17 at step 10, 0.35 at step 100). The steered member against stronger baselines (s2, points):

| comparison | 16 labels | 64 labels | full |
|---|---|---|---|
| readout s2 member − raw columns | +10.7 ± 7.5 | +5.4 ± 2.5 | +2.9 ± 0.9 |
| readout s2 member − anchor tap 0 | +12.4 ± 5.0 | +6.5 ± 2.4 | +1.4 ± 0.4 |
| readout s2 member − anchor taps concatenated | +31.1 ± 6.5 | +8.0 ± 2.0 | −0.1 ± 0.5 |
| anchor + readout s2 − raw + anchor | +14.2 ± 5.5 | +6.4 ± 3.0 | +2.3 ± 0.9 |

### Q1: how far the walks move (held-out rows, step 100, mean over seeds and members)

| model | CKA tap 2 | CKA tap 3 | CKA final | affine R² tap 1 | affine R² final | out-of-sample novelty | held-out output MSE | source agreement |
|---|---|---|---|---|---|---|---|---|
| independent A anchors | 0.963 | 0.940 | 0.942 | 0.942 | 0.968 | 0.043 | 6.60 | n/a |
| random walk | 0.995 | 0.995 | 0.994 | 0.977 | 0.995 | 0.005 | 0.41 | 0.971 |
| readout s2 | 0.984 | 0.993 | 0.995 | 0.988 | 0.994 | 0.009 | 0.35 | 0.973 |
| residual bank (3 members) | 0.840 | 0.810 | 0.844 | 0.996 | 0.963 | 0.107 | 0.25 | 0.980 |
| residual, first member | 0.608 | 0.533 | 0.598 | 0.994 | 0.922 | 0.264 | 0.44 | 0.973 |
| logdet bank (2 members) | 0.956 | 0.972 | 0.984 | 0.997 | 0.992 | 0.020 | 0.25 | 0.979 |
| B: independent B anchor | 0.974 | 0.966 | 0.980 | 0.970 | 0.969 | 0.031 | 0.021 | |
| B: readout s2 | 0.500 | 0.476 | 0.432 | 0.968 | 0.925 | 0.075 | 0.060 | |
| B: residual bank | 0.750 | 0.273 | 0.013 | 0.973 | 0.153 | 0.847 | 0.074 | |

Independent A anchors differ in source logits by 6.6 (held-out MSE / 2) against 0.2 to 0.5 for walks, so the walks do preserve the source function far more tightly than independent training does. Residual steering drops CKA well below the independent level in the hidden layers, but the members stay at least as affine-predictable from the anchor as independent anchors are (affine R² ≥ 0.92 against 0.968), except at the final tap of the first residual member. The readout walks barely move the representation in either metric (final-tap affine R² 0.994): the large readout gains live in a small-variance part of the representation. That is still new linear information, since the anchor's full-label R² of 0.52 cannot be raised by any affine map of its own representation, but it is a small geometric change. CKA is not affine-invariant, so it overstates dissimilarity whenever variance is redistributed; the brief's Q1 criterion (CKA and affine R² against independent models) therefore gives a split verdict.

Head spectra: A's 4-output head keeps its smallest singular value (0.455 anchor; 0.29 to 0.48 members). B's 72-output head has a weakest direction at 0.127, and the residual walk drives it to 0.000 and puts the new "novelty" (0.85) there: the head-rank collapse seen in the round-3b scratch audit, now in a deeper network.

### Q4 and Q5: banks (supervised anchor, points)

| comparison | s2 64 | s2 full | s3 64 | s3 full | s4 64 | s4 full | s2·s3 full |
|---|---|---|---|---|---|---|---|
| anchor + residual ×3 − anchor | +39.8 ± 20.7 | +31.2 ± 2.6 | +27.7 ± 32.5 | +23.6 ± 5.9 | +23.0 ± 14.3 | +8.8 ± 1.7 | +23.2 ± 5.9 |
| − anchor + random ×3 | +30.5 ± 28.6 | +0.4 ± 3.3 | +13.0 ± 28.7 | −2.1 ± 3.7 | +21.3 ± 15.1 | −0.4 ± 1.3 | −10.0 ± 5.5 |
| − independent ×3 (matched count) | +34.7 ± 24.2 | +2.6 ± 4.3 | +26.3 ± 22.7 | +1.4 ± 1.2 | +24.2 ± 13.7 | +1.5 ± 0.9 | −4.7 ± 3.9 |
| − independent ×7 (matched wall time, capped) | +43.2 ± 17.9 | −3.9 ± 4.6 | +33.6 ± 28.4 | −5.1 ± 2.2 | n/a | n/a | −16.4 ± 5.1 |
| − wider anchor | +23.5 ± 29.0 | +7.8 ± 6.0 | +10.6 ± 33.7 | +5.5 ± 3.0 | +15.5 ± 13.0 | +0.7 ± 0.9 | +3.2 ± 7.1 |
| anchor + logdet ×2 − anchor + random ×3 | +24.8 ± 17.6 | −1.0 ± 4.6 | +20.8 ± 15.7 | −2.0 ± 3.4 | +18.2 ± 3.8 | −1.0 ± 1.1 | −12.0 ± 4.7 |
| anchor + residual ×3 − raw + anchor | −47.5 ± 18.1 | −8.3 ± 3.7 | −52.8 ± 27.3 | −9.8 ± 2.4 | | | |

Matched wall time: an A anchor trains in 19 s; an HNC member costs 250 s (random), 330 to 380 s (readout) and 470 to 580 s (residual, logdet), 13 to 30 times more. The 7-member independent ensemble is far short of what a 3-member residual bank's wall time buys (about 90 anchors).

### Anchor B (VIME)

| comparison (points) | s2 16 | s2 64 | s2 full | s3 16 | s3 full | s4 16 | s2·s3 64 |
|---|---|---|---|---|---|---|---|
| readout s2 member − anchor | +13.3 ± 6.2 | +7.2 ± 2.1 | +2.1 ± 0.8 | −46.6 ± 12.1 | −3.0 ± 1.1 | −35.8 ± 6.4 | +26.0 ± 16.2 |
| residual member − anchor | −56.7 ± 13.3 | −15.4 ± 2.9 | −6.3 ± 1.2 | −52.8 ± 17.2 | −7.4 ± 0.6 | −48.6 ± 6.9 | −18.9 ± 17.6 |
| anchor + residual ×3 − independent ×1 | −13.8 ± 7.8 | −1.4 ± 1.5 | +0.3 ± 0.5 | −12.6 ± 4.2 | +0.2 ± 0.2 | −40.3 ± 6.6 | −13.5 ± 5.9 |

The VIME anchor already decodes s2 at 0.92 and s4 at 0.997, so the ceiling is low; still, the same readout steering that adds 42 points to A adds 2 to B at full labels, and costs other factors heavily at low labels.

### Acceptance rule

Readout s2 under `accept='objective'` and `accept='drift'` give the same probe gains (+41.7 both at full labels). Under the drift rule 40 % of readout steps lowered the steering objective (it is noisy), and the walk drifted further (held-out MSE 0.35 against 0.19) for no extra gain. For residual steering, the first member never had a decreasing step, so the two rules produced the identical walk; later members had 15 % decreasing steps. The paper's drift-only rule changes nothing that matters here.

## Verdict

The paper's Appendix H phenomenon reproduces cleanly in a controlled tabular world with a supervised anchor whose preserved output is low-rank: continuation can move information about any chosen latent factor into the final representation, selectively, at almost no cost to the source function, and the gain is largest at low labels. It does not create information the network lacks. The steered factor was already in the anchor's earlier layers and in the raw columns, and the steered member only slightly beats those (2 to 3 points at full labels, 5 to 12 at 64 labels). The useful lever is the readout objective, which uses labels of the target factor; label-free novelty steering behaves like the round 1 and 2 banks (useful against the anchor, roughly matched by random directions and by independent ensembles at full labels, ahead only at 64 labels with wide intervals). With a full-rank reconstruction head, freedom collapses into an output-invisible coordinate and steering hurts.

For round 3b this means: (1) the method works as a mechanism when the preserved output is narrow, so K3's narrow SSL projectors are the right direction; (2) any tabular claim should be tested against the anchor's own intermediate layers and raw columns, which here are as good as HNC at full labels; (3) unsupervised novelty objectives, not the solver or the acceptance rule, are now the weakest link.

## Caveats

- One generator family; the factors are cleanly separable and the source task is easy. The anchor's final layer discarding s2 and s3 is a property of this setup, not a general fact about tabular encoders.
- Readout steering uses labels of the target factor on 1,024 steering rows, so it is a controlled replication, not a label-free method. At 16 and 64 probe labels, the walk has seen far more labels than the probe.
- 100-step walks with a tolerance of about 6e-4 of the logit scale. The readout gain saturates by step 10; longer walks were not needed for Q2 and Q3 but might change Q1 (K4 covers long walks).
- Probe pruning (see Setup) leaves s4 unscored on the tap sets and the 7-member ensemble.
- Q1 depends on the metric: CKA and affine R² disagree for residual steering.
- B's ceiling is high, so "weakens sharply" is partly a ceiling effect.

## Notes for the README

- K2 (`results/k2_latent_factors/`): in a 4-factor synthetic world, a supervised anchor (4 source logits preserved, 64-d representation) lets HNC readout steering lift a discarded factor's held-out R² from 0.52 to 0.93 (full labels) and from −0.03 to 0.91 (64 labels) while keeping 97 % of source predictions; steering one factor up and another down works too (+40 / −34). The information was already in the anchor's first layer and raw columns; the member beats them by only 1 to 3 points at full labels.
- Label-free residual and logdet banks behave as in rounds 1 and 2: gains over the anchor, ties with random-direction and independent banks at full labels, ahead only at 64 labels with wide intervals; an HNC member costs 13 to 30 independent anchors.
- With a VIME anchor (full-rank linear heads), readout steering adds only 2 points, and residual steering collapses the head and hurts every probe.
- Solver settings for deeper supervised anchors: relative damping 1e-3 with Jacobi CG 50 (residual under 0.15); scale the drift tolerance to the logit size.
