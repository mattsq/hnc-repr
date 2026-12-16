# K4: long continuation walks with paper-style acceptance

## Question

If HNC is run as numerical continuation (hundreds of steps, a converged projection, the paper's drift-only acceptance rule) rather than as a 10 to 40 step local perturbation, how far do walks get from the anchor? Do they move further than independently pretrained anchors of the same recipe? Does the acceptance rule matter? Does the movement become probe gain?

## Short answer

- **Yes, novelty-steered walks pass the independent-model dissimilarity quickly, while staying much closer in function.** Residual-steered walks fall below the least similar independent anchor in linear CKA by step 25 to 100, and in affine R² by step 25 to 250, on all three setups. At 500 to 1,000 steps they reach CKA 0.02 to 0.08 and affine R² 0.13 to 0.30 against the anchor, compared with 0.83 to 0.97 and 0.86 to 0.97 between independent anchors. Their held-out teacher MSE stays at 3e-3 to 7e-3, which is 2 to 30 times closer to the anchor's function than an independent anchor is (1e-2 to 1e-1). This reproduces, in tabular form, the paper's headline geometric result.
- **Undirected (random) walks go almost nowhere** at step 0.1: CKA ≥ 0.99 after 500 to 1,000 steps on every setup. Random null-space directions barely touch the final embedding.
- **The acceptance rule matters a lot, but only by stopping walks.** Under our old rule (accept only if the steering objective does not fall), 13 of 24 paired steered walks stalled completely (0 accepted steps per window) and were stopped by the saturation check at step 250 or 500. Under the paper's drift-only rule every walk accepted every step. When both rules keep moving, the trajectories are the same or nearly so: the drift rule accepted only 0 to 125 objective-lowering steps per walk.
- **On linear heads the movement is head-rank collapse, as predicted.** On the small anchor, residual walks end with the member head's smallest singular value at 0.1 % of the largest, and 95 to 99 % of the member's embedding variance in directions the outputs cannot see. Logdet walks do not collapse the head, but stay 96 % affine in the anchor even when CKA falls to 0.6. **On MLP heads (F3 anchor) there is no collapse** (invisible share 0 throughout), yet affine R² still falls to 0.16 to 0.30, so the strong-anchor movement is real, distributed change.
- **Movement does not turn into probe gain.** The (anchor + member) gain over the anchor is largest at step 25 and shrinks with walk length: strong-synthetic +4.0 ± 1.5 points at step 25, +1.4 ± 2.7 at step 500; small-synthetic logdet +5.6 ± 2.9 at step 25, +2.7 ± 2.8 at step 1,000. At 64 labels every steered walk is at or below the anchor (−0.1 to −2.1 points) at every step after 25. On adult the gain is +0.3 to +0.8 points, the same as adding one independent anchor (+0.3 ± 0.5). A raw linear probe still beats the anchor by 5 points on synthetic.

**Verdict.** The critique was right that our 20-step walks never explored the solution manifold: long walks reach representations far more different from the anchor than independent training does. That is not what limits HNC here. More distance gives no more probe value, and at 64 labels it costs some.

## Setup

- **Code.** `hnc_repr/walks.py` (walk runner and diagnostics; no weights saved), `hnc_repr/experiments/long_walks.py` (driver), `hnc_repr/experiments/long_walks_report.py` (analysis), `tests/test_walks.py` (6 tests).
- **Setups.** `small-synthetic`: the round 1 anchor (width 64, embedding 16, linear heads, 300 steps), 9,000 parameters. `strong-synthetic` and `strong-adult`: the F3 recipe for large tables (width 256, MLP heads, unweighted mask loss, up to 10k steps, SSL-validated early stopping), 94k and 155k parameters. Data, splits and corruption follow F3 stage 2 (256 steering rows, preserved outputs on clean and corrupted steering rows).
- **Walks.** Step size 0.1 (L2 in parameter space), tolerance 1e-3 on drift from the *anchor's* outputs (cumulative, mean squared error / 2), 6 restore steps, the first step random. Objectives: random (no objective), residual novelty against the anchor, logdet against the anchor. Acceptance: `objective` (old) and `drift` (paper). Solvers: fixed damping 1e-2 with CG 50, and relative damping 1e-3 × λmax (re-estimated every 10 steps) with CG 100. Length: 1,000 steps (small) and 500 (strong).
- **Stopping.** Held-out teacher MSE above 1e-2, or saturation: CKA, affine R² and relative embedding change all moved less than 0.005 between two checkpoints after step 250. No walk hit the MSE budget. Every saturation stop was a walk the objective rule had stalled.
- **Checkpoints.** 10, 25, 50, 100, 250, 500 and 1,000. Probes at 25, 100, 250, 500 and 1,000.
- **Diagnostics** on the source hold-out rows (disjoint from steering): held-out teacher MSE; reconstruction MSE and mask AUROC; linear CKA and affine R² of member on anchor (OLS on [anchor, 1]); out-of-sample residual novelty against the anchor; relative embedding and weight change; spectrum of the decoder metric M = mean J(x)ᵀJ(x), with J = ∂output/∂z (for linear heads, √eig M are the head's singular values); "invisible share", the fraction of member embedding variance in directions whose output singular value is below 1 % of the largest; and the share of Δz along the anchor's weakest output direction (1/16 = 0.06 would be uniform).
- **Calibration.** 5 anchors per seed (the anchor and 4 independently pretrained with seeds +100 to +103, the same recipe and data); 10 pairs per seed.
- **Probes.** Protocol v2. Classification uses `evaluation.tuned_probe`, on the F3 pooled probe partition with 5 stratified 50/50 resplits per seed (not 10, to save time), at full labels and a class-covering 64-label subset. Reported: (anchor + member) minus anchor, and minus the random walk of the same solver at the same step, paired over seeds.
- **Seeds and statistics.** 3 seeds (0 to 2), so this is scouting by the round 3b rules. Intervals are 95 % t-intervals over per-seed paired differences.
- **Pruning.** logdet was dropped for the strong anchors to fit the budget. The brief allows pruning objectives before seeds. 66 walks in all, about 2.5 hours on 4 cores.
- **Solver.** Every projection converged: the mean CG relative residual per window was at most 0.007 and the maximum single-step residual was 0.135. The rule is under 0.3.

## Paper check

The paper PDF (arXiv 2609.38081) could be read through the web fetch tool, not from the container. Settings found:

| item | paper | K4 |
|---|---|---|
| acceptance | loss ceiling only (Algorithm 1); ceiling 1e-2 in the RNN walks | `drift`: tolerance only; also `objective` for comparison |
| cutoff / damping | relative: μ = μ_rel λ₁, μ_rel in [1e-7, 1e-3] "chosen per experiment"; steered RNN walks use 1e-7 | relative 1e-3 and fixed 1e-2 |
| steering solver | plain CG, n_CG = 200 from zero, early exit at 1e-8; no preconditioner | plain CG 100 (relative) or 50 (fixed), converged |
| step size | steered: η from 0.03, halving to 5e-4; undirected: η from 1.0, ×1.1 on accept, ≤ 4.0 | fixed 0.1, halving on rejection |
| restore steps | 12 | 6 |
| walk length | RNN 600 steps (DSA-steered 2,000); undirected 600 | 500 to 1,000 |
| relinearisation | every step (steered); every 20 accepted steps (undirected, explicit eigenbasis by LOBPCG) | every step; λmax every 10 steps |
| comparison with independent models | 1 − CKA (and DSA) for RNNs; for ViT, max-over-layers CKA, endpoint less similar than 7 trained comparison models | final-embedding CKA and affine R² against 4 independent anchors |

The ViT step counts and settings were in a part of the PDF the fetch could not read. Remaining differences: our walks probe one layer (the final embedding), not every block. Our undirected walks use a fixed small step, not the paper's adaptive one up to 4.0, which is the likely reason they barely move. At damping 1e-7 λ₁ with CG 200, the paper's CG cannot be converged (condition number around 1e7). Its "projection" is therefore a Krylov filter, not a solved soft projection; ours is solved.

## Results

### Independent anchors are very similar to each other

| setup | pairwise CKA (min / median / max) | pairwise affine R² | independent anchor's teacher MSE against the anchor | anchor σmin/σmax |
|---|---|---|---|---|
| small-synthetic | 0.83 / 0.88 / 0.92 | 0.89 / 0.91 / 0.92 | 0.095 | 0.39 |
| strong-synthetic | 0.94 / 0.96 / 0.97 | 0.94 / 0.96 / 0.97 | 0.032 | 0.68 |
| strong-adult | 0.92 / 0.94 / 0.95 | 0.86 / 0.89 / 0.90 | 0.014 | 0.21 |

### Steered walks pass that dissimilarity within 25 to 250 steps

Mean over 3 seeds, drift acceptance (full tables per checkpoint, objective and solver in `tables.md`; figures `trajectory_*.png`).

| setup | walk | step | held-out MSE | CKA | affine R² | novelty | invisible share | σmin/σmax |
|---|---|---|---|---|---|---|---|---|
| small-synthetic | residual, fixed 1e-2 | 25 / 100 / 250 / 1000 | 1.8e-3 → 3.4e-3 | 0.97 / 0.59 / 0.19 / 0.05 | 0.99 / 0.90 / 0.54 / 0.22 | 0.78 | 0 / 0 / 0.53 / 0.95 | 0.29 → 0.001 |
| small-synthetic | residual, relative 1e-3 | 25 / 100 / 250 / 1000 | 2.1e-3 → 3.7e-3 | 0.82 / 0.28 / 0.11 / 0.04 | 0.96 / 0.66 / 0.38 / 0.18 | 0.82 | 0 / 0.24 / 0.63 / 0.96 | 0.16 → 0.001 |
| small-synthetic | logdet, fixed 1e-2 | 25 / 100 / 250 / 1000 | 1.8e-3 → 2.5e-3 | 0.97 / 0.93 / 0.87 / 0.66 | 0.99 / 0.99 / 0.98 / 0.96 | 0.04 | 0 | 0.34 → 0.08 |
| small-synthetic | random | 1000 | 6.7e-4 | 0.99 | 1.00 | 0.002 | 0 | 0.38 |
| strong-synthetic | residual, fixed 1e-2 | 25 / 100 / 250 / 500 | 2.7e-3 → 5.9e-3 | 0.92 / 0.51 / 0.17 / 0.08 | 0.93 / 0.73 / 0.42 / 0.25 | 0.75 | 0 | 0.48 → 0.12 |
| strong-synthetic | residual, relative 1e-3 | 25 / 100 / 250 / 500 | 2.1e-3 → 6.6e-3 | 0.80 / 0.11 / 0.08 / 0.06 | 0.89 / 0.32 / 0.24 / 0.19 | 0.81 | 0 | 0.40 → 0.09 |
| strong-synthetic | random | 500 | 1.6e-4 | 1.00 | 1.00 | 0.000 | 0 | 0.69 |
| strong-adult | residual, fixed 1e-2 | 25 / 100 / 250 / 500 | 2.5e-3 → 5.3e-3 | 0.92 / 0.59 / 0.20 / 0.07 | 0.93 / 0.78 / 0.52 / 0.30 | 0.70 | 0 | 0.20 → 0.08 |
| strong-adult | residual, relative 1e-3 | 25 / 100 / 250 / 500 | 2.6e-3 → 5.4e-3 | 0.70 / 0.13 / 0.05 / 0.03 | 0.84 / 0.38 / 0.22 / 0.16 | 0.84 | 0 | 0.16 → 0.03 |
| strong-adult | random | 500 | 1.2e-4 | 1.00 | 1.00 | 0.000 | 0 | 0.21 |

First checkpoint below the least similar independent anchor of the same seed (CKA; affine R²), drift acceptance:

| setup | residual, fixed | residual, relative | logdet, fixed | logdet, relative | random |
|---|---|---|---|---|---|
| small-synthetic | 50, 100, 50; 100, 250, 100 | 25, 25, 25; 50, 100, 50 | 250, 250, 500; never | 50, 25, 250; never | never |
| strong-synthetic | 25, 50, 25; 25, 50, 25 | 25, 25, 25; 25, 25, 25 | not run | not run | never |
| strong-adult | 25, 100, 25; 50, 250, 100 | 25, 25, 25; 25, 50, 50 | not run | not run | never |

Relative damping 1e-3 (about 2e-3 to 2e-2 absolute here) moves faster per step than fixed 1e-2 and gets there in fewer steps, at 1.4 to 1.8 times the cost per step.

**CKA alone overstates novelty.** The small-anchor logdet walks fall below the independent anchors in CKA (0.60 to 0.66 at step 1,000) while staying 96 % affine in the anchor. CKA is not invariant to non-orthogonal linear maps, so a rescaled copy of the anchor can look "more different than an independent model". Affine R² (and the residual novelty that goes with it) is the right yardstick for "new linearly available information"; by that yardstick only residual steering escapes.

### Where the movement goes

- **Linear heads (small anchor): head-rank collapse.** Residual walks first shrink one head direction (σmin/σmax 0.29 → 0.03 by step 250), then grow embedding variance the outputs cannot see: 53 to 63 % of the variance is invisible by step 250 and 95 to 99 % by step 1,000. 43 to 45 % of Δz lies along the anchor's single weakest output direction (uniform would be 6 %). This confirms the round 3b scratch audit across 3 seeds and 1,000 steps. At the end, the member's "novelty" is almost entirely an output-invisible coordinate.
- **MLP heads (strong anchors): no collapse, real distributed change.** Invisible share stays 0 on every walk, and the decoder metric keeps effective rank 9.8 to 14.2 of 16. σmin/σmax does fall (0.48 → 0.09 to 0.12 on synthetic, 0.20 → 0.03 to 0.08 on adult). On adult with relative damping, 59 % of Δz is along the anchor's weakest output direction, so movement still prefers weakly constrained directions, but it is not hidden from the outputs. Affine R² of 0.16 to 0.30 at near-preserved function means these members carry a lot of information the anchor's embedding does not expose linearly.
- **Random directions do not reach the embedding.** At step 0.1 for 500 to 1,000 steps, random walks move the weights by 5 to 27 % (relative) and leave CKA at 0.99 to 1.00. Most of the soft null space is parameter motion that does not change the final embedding. That is K1's observability question; K4 only shows it is large.

### Acceptance rule

Paired drift-minus-objective differences at the last checkpoint both walks reached:

| setup | walk | accepted fraction (objective / drift) | objective-lowering steps taken by the drift rule | ΔCKA | Δaffine R² | Δprobe full (points) |
|---|---|---|---|---|---|---|
| small-synthetic | residual, fixed | 0.19 / 1.00 | 13 | −0.64 ± 0.30 | −0.42 ± 0.73 | −1.5 ± 0.5 |
| small-synthetic | residual, relative | 0.71 / 1.00 | 7 | −0.08 ± 0.35 | −0.11 ± 0.46 | +0.3 ± 1.3 |
| small-synthetic | logdet, fixed | 0.10 / 1.00 | 125 | −0.10 ± 0.01 | −0.01 ± 0.01 | −2.0 ± 1.5 |
| small-synthetic | logdet, relative | 0.11 / 1.00 | 82 | −0.14 ± 0.02 | −0.02 ± 0.01 | −0.7 ± 4.6 |
| strong-synthetic | residual, fixed | 0.69 / 1.00 | 2 | −0.06 ± 0.14 | −0.11 ± 0.26 | +0.3 ± 1.6 |
| strong-synthetic | residual, relative | 0.78 / 1.00 | 6 | −0.01 ± 0.03 | −0.03 ± 0.07 | −0.0 ± 0.5 |
| strong-adult | residual, fixed | 0.44 / 1.00 | 2 | −0.43 ± 0.98 | −0.25 ± 0.57 | −0.0 ± 0.3 |
| strong-adult | residual, relative | 1.00 / 1.00 | 0 | 0 | 0 | 0 |

Under the objective rule a walk can reach a point where every candidate step lowers the objective after restoration. It then rejects every step from there on and stalls; 13 of 24 paired steered walks stopped this way. F3's 99.6 % acceptance at 20 steps did not show this, because the stall starts after 25 to 100 steps (small anchor) or 250 (strong). The drift rule removes the stall and takes very few objective-lowering steps. It is the right default for long walks, but it does not change the probe picture: the extra distance it buys gives no probe gain (−2.0 to +0.3 points).

### Probes: more distance, less gain

(anchor + member) minus anchor, in accuracy points, drift acceptance, paired over 3 seeds:

| setup | walk | step 25 full | step 100 full | last step full | step 25, 64 labels | last step, 64 labels |
|---|---|---|---|---|---|---|
| small-synthetic | residual, fixed | +3.4 ± 2.1 | +1.1 ± 3.9 | +1.2 ± 4.7 (1000) | −0.3 ± 0.2 | −1.9 ± 9.3 |
| small-synthetic | logdet, fixed | +5.6 ± 2.9 | +4.0 ± 6.6 | +2.7 ± 2.8 (1000) | −0.6 ± 0.5 | −1.3 ± 3.2 |
| small-synthetic | random, fixed | +2.0 ± 3.5 | +0.6 ± 2.4 | +0.3 ± 0.8 (1000) | −0.1 ± 0.3 | +0.1 ± 0.3 |
| strong-synthetic | residual, fixed | +4.0 ± 1.5 | +2.7 ± 1.9 | +1.4 ± 2.7 (500) | −0.2 ± 0.2 | −1.8 ± 5.7 |
| strong-synthetic | residual, relative | +3.5 ± 3.5 | +2.3 ± 4.4 | +1.8 ± 3.9 (500) | −0.9 ± 0.4 | −1.8 ± 5.4 |
| strong-adult | residual, fixed | +0.4 ± 0.2 | +0.3 ± 0.1 | +0.7 ± 0.8 (500) | −0.1 ± 0.6 | −0.3 ± 1.1 |
| strong-adult | residual, relative | +0.3 ± 0.3 | +0.4 ± 0.1 | +0.4 ± 0.8 (500) | +0.1 ± 0.7 | −0.1 ± 2.5 |

References on the same splits: anchor + one independent anchor minus anchor, full labels, small-synthetic +2.7 ± 2.1, strong-synthetic +1.4 ± 3.6, strong-adult +0.3 ± 0.5; raw linear minus anchor, full labels, +4.9 ± 1.0, +5.0 ± 1.0, +0.6 ± 2.4. Steered walks minus the random walk at the same step: strong-synthetic residual +4.1 ± 1.6 at step 25, +1.3 ± 3.0 at step 500; strong-adult +0.4 ± 0.2 and +0.8 ± 0.9 (full table in `tables.md`).

On synthetic the gain peaks at the shortest checkpoint and shrinks as the walk goes on, the opposite of what "explore further" predicts. A short walk (step 25, CKA 0.8 to 0.97) gives about the same full-label gain as F2/F3 found at 20 to 40 steps. Going 20 to 40 times further roughly halves it, with intervals that include zero. At 64 labels no setting beats the anchor at any step. On adult nothing exceeds what one independent anchor adds. None of these configurations beats raw features on synthetic.

### Cost

Seconds per continuation step (mean, including restoration and backtracking): small anchor 0.14 (random) to 0.54; strong anchors 0.55 (random) to 1.9. Reaching the independent-dissimilarity level (about 25 steps at relative damping) costs about 25 to 45 s on the strong anchors, comparable to one independent pretrain (12 to 50 s). A full 500-step walk costs 10 to 40 independent pretrains. Under the objective rule, stalled walks spend most of their time on backtracking: up to 3,800 backtracks per 250 steps, against 650 under the drift rule.

## Verdict

- **H (geometric) supported.** With drift acceptance and a converged projection, residual-steered walks of 250 to 1,000 steps preserve the function (held-out MSE ≤ 7e-3) while moving further from the anchor than independent anchors are, by CKA and by affine R², from step 25 to 250.
- **H (linear heads) supported.** With linear heads that movement is head-rank collapse into an output-invisible coordinate and gives no probe gain.
- **H (MLP heads) partly supported.** With MLP heads the movement is distributed (no invisible coordinate), but it still gives no more probe gain than a short walk or an independent anchor.
- **Acceptance rule.** Switch long walks to `accept='drift'`. The old rule stalls them. Switching does not change any probe conclusion.
- **Walk length is not the bottleneck.** The critique's item 3 (insufficient exploration) is resolved: we can now travel far. Distance in representation space, beyond about 25 steps, does not buy linear-probe value on these tables.

## Caveats

- 3 seeds, scouting. One table besides synthetic. logdet not run on strong anchors. Probes use 5 resplits instead of 10.
- Only the final 16-dimensional embedding is probed and compared. The paper compares every block. K3 (wide multilayer encoders, per-tap probes) is where per-layer movement gets tested.
- Our independent anchors share data, recipe and splits and differ only in seed. They are a narrow reference, and the paper's comparison set (7 trained models plus an untrained one for the ViT) is wider.
- The "invisible share" threshold (singular value < 1 % of the largest) is strict. MLP-head members do show strongly anisotropic decoders (σmin/σmax 0.03 to 0.12), so partial invisibility is not ruled out.
- Undirected walks used a fixed step of 0.1, not the paper's adaptive step (up to 4.0) with an explicit eigenbasis, so "random walks go nowhere" holds only for this step regime.
- Walk means at late checkpoints average only the seeds still running. Under the objective rule some seeds stopped at 250 or 500 (the `n` column in `tables.md`).
- The machine restarted twice during the run. Finished units were kept, interrupted ones reran from scratch, and the runs are deterministic per unit.

## Notes for the README

- Add `hnc_repr/walks.py` (`run_walk`, `WalkConfig`, `Diagnostics`, `pairwise_similarity`) and `hnc_repr/experiments/long_walks.py` (`prepare`, `calibrate`, `walks`, `analyze`) to the module list. `Diagnostics` computes the round 3b standard walk diagnostics for TabularEncoder-style models, including the decoder-Jacobian spectrum for MLP heads. Use K1's `representation_freedom_report` instead when it lands.
- K4 result, one line: residual-steered walks with `accept='drift'` go past independent-model dissimilarity (CKA and affine R²) within 25 to 250 steps at near-preserved function, but probe gain peaks at about step 25 and shrinks after; linear heads collapse into an output-invisible coordinate, while MLP heads change in a distributed way that still gives no probe gain.
- Recommend `accept='drift'` for any walk over about 50 steps: the default objective rule stalled 13 of 24 long steered walks.
- CKA alone overstates novelty (logdet walks reach CKA 0.6 while 96 % affine in the anchor); report affine R² or out-of-sample residual novelty alongside it.
- Paper settings recorded in this report's "Paper check" table.
