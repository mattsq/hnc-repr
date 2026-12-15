# K1: Exact projection and representation-freedom audit

Round 3b brief K1 (`plans/round3b-briefs.md`). Solver additions: `hnc_repr/core.py`. Diagnostics: `hnc_repr/projection_audit.py`. Driver: `hnc_repr/experiments/projection_audit.py`; tables: `hnc_repr/experiments/projection_audit_report.py` → `tables.md`, `summary.json`; raw per-unit JSON in `small/` and `strong/`. Tests: `tests/test_projection_audit.py`.

## Question

1. Is the CG direction the soft null-space projection it is meant to be, and at what setting?
2. What is the effective constrained rank against parameter count and embedding size?
3. How much of a steering gradient survives the projection, and how much of what survives moves the probed representation in a way that is not just an affine reparametrisation?
4. Is affine equivalence (or head-rank collapse) the whole story at our default settings?
5. Which embedding size or preserved-output configuration admits real freedom (input to K3)?

## Short answer

- **The CG direction is faithful at CG 50 early in a walk, but not later, and it barely matters.** Against the dense solve at damping 1e-3, CG 50 has cosine ≥ 0.998 and relative error 2 to 6 % at the anchor and up to step 20, but at step 40 of the loose walk the curvature has grown and CG 50 falls to cosine 0.975 and relative error 0.23 (residual 1.7). Damping 1e-2 with CG 50 is accurate everywhere (relative error ≤ 0.007), and CG 200 is accurate at both dampings. CG 12 is never faithful (relative error 0.2 to 0.8). Yet walks with CG 50 and with an exactly solved projection end in the same place on every measure (affine R², novelty, head spectrum, probe gain), on the small anchor (5 seeds) and the strong anchor (3 seeds). On the strong anchor the projection is easy on synthetic and adult (top eigenvalue 0.4 to 0.8, CG 50 relative error ≤ 4 %) and hard on abalone (top eigenvalue 18 to 68, converged CG needs 600 to 1,000 iterations, CG 50 residual 3.4), but the abalone walks still match.
- **The effective constrained rank is small against the parameter count, but almost all of the freedom it leaves is affine in the representation.** At damping 1e-3 about 1,000 to 1,350 of 7,000 to 8,000 eigenvalues of G lie above μ (13 to 19 %). Of the 5,900 to 7,200 near-null directions, only 1 to 5 % leave the embedding unchanged, so the near-null space is not mostly parameter symmetries. But **88 to 96 % of the embedding change those directions induce is an affine function of the anchor embedding** (non-affine share 4 to 12 % on held-out rows, 4 to 9 % on the steering rows). This is the critique's affine-equivalence argument, confirmed at first order: the 16-dimensional embedding is fully constrained by a full-column-rank head (singular values 0.6 to 2.0, minimum over maximum 0.32 to 0.36).
- **Survival:** the exact projection keeps 53 to 66 % of the residual gradient's norm along the walk (logdet 37 to 59 %, CKA 41 to 68 %, a random direction 84 to 89 %). What survives moves the embedding mostly affinely (non-affine share of the projected first-order change: 1 to 55 %, highest for residual steering on synthetic mid-walk).
- **Affine equivalence plus head-rank collapse is the whole story at our defaults, and it is a property of the exact null space, not of CG error.** With the exact projection, walks keep members 74 to 99 % affine in the anchor until the member's head loses rank. In the loose 40-step walk the smallest head singular value falls 1,000-fold (minimum over maximum from 0.32 to 0.0002 to 0.0003), and 45 to 64 % of the embedding change lies along the anchor head's single weakest direction. Only then does affine R² fall (to 0.13 on synthetic). The coordinate that the collapsed head no longer sees is novel (novelty 0.58 to 0.92) but carries no probe information: adding it to the anchor gains +0.0 ± 0.3 points over adding a random coordinate of the same member. On synthetic, a kernel ridge fit recovers 68 % of the member from the anchor (affine 13 %), so much of the rest is a nonlinear reparametrisation.
- **No member gives a reliable probe gain.** Anchor + one exact member, 5 seeds: breast-cancer −0.4 to −0.1 points; synthetic +0.8 to +1.5 at full labels and −0.6 to −1.5 at 64 labels. The one interval clearly above zero is synthetic CG 12, regime A (+3.2 ± 1.4 at full labels), a walk that barely moves the embedding (affine R² 0.98). That replicates F1: under-solved directions carry drift-visible features. The acceptance rule makes no difference (`objective` and `drift` give the same numbers; the drift rule let the objective fall in about 2 of 40 steps).
- **The rank sweep says where real freedom is:** preserving fewer outputs than the embedding has dimensions frees the walk without head collapse, while a wider embedding with a 64-wide backbone does not, because the last layer is then square and any change through it is affine. Preserving only 4 reconstruction columns (12 or 60 free embedding dimensions) drops affine R² to 0.16 at step 40 of the default-size walk A on synthetic, with the preserved head intact (minimum over maximum 0.84) and kernel R² only 0.40: this is the one cell where members carry substantially new, nonlinear information. Its probe gains (+2.0 ± 4.6 and +2.5 ± 2.2 points full labels; −1.3 to −1.5 at 64 labels; 3 seeds) are not reliably above zero. With embedding 64, the first-order non-affine share falls to 1 to 3 %, and members stay 69 to 97 % affine at walk A.
- **MLP heads (strong anchor) remove the collapse mechanism but not the conclusion.** The decoder Jacobian keeps 15 or 16 of 16 singular values above 1 % of the largest along the loose walk, although its smallest over largest falls to 0.004 to 0.05 (abalone lowest); at step 20 members are 90 to 93 % affine in the anchor, and at step 40 of the loose walk affine R² falls to 0.09 to 0.30 while kernel R² stays 0.85 to 0.97: the members are largely nonlinear functions of the anchor. Single-member gains: synthetic +4.5 ± 4.1 (walk A) and +2.8 ± 0.6 (walk B) at full labels, adult +0.5 ± 1.1, abalone noisy; none at 64 labels.

## Setup

### Solvers (`core.py`, additions only; defaults and existing tests unchanged)

- `gauss_newton_matrix(output, theta)`: dense G = JᵀJ/n by chunked vectorised VJPs; accepts a list of row-chunk callables, which makes assembly much cheaper. Practical up to about 2·10⁴ parameters (about 40 s for 7k parameters and 20k outputs on one core).
- `exact_soft_project(G, g, μ)`: (I + G/μ)⁻¹ g by Cholesky (or a supplied eigendecomposition), in float64.
- `output_kernel`, `woodbury_soft_project`: the exact solve in output space, g − Jᵀ(mμI + JJᵀ)⁻¹Jg, for a row subsample (m up to a few thousand outputs); J is never stored.
- `continuation_step(..., projection='exact' | 'woodbury', exact_outputs=...)`. Default `'cg'`.
- Cherry-picked from the stopped G2 branch (`claude/project-thread-qevkpc`, core.py only): `cg(..., history=True)`, `lanczos_spectrum`, `projected_curvature`, `continuation_step(cg_history=, curvature=)`, merged with `accept='drift'` from the base branch.
- Tests check the dense, Cholesky, eigendecomposition, Woodbury and CG solves against `torch.linalg.solve`, that exact and Woodbury steps stay in the null space, and (`test_null_space_changes_are_affine_on_constrained_rows`) the critique's affine-equivalence argument itself on a toy encoder: with full-column-rank linear heads, exact null directions change the embedding only affinely on the constrained rows.

### "Exact" walks

Each step of an "exact" walk solves the projection with CG run to a relative residual of 1e-5 (at most 1,000 iterations; 3,000 for the strong anchor). At every audit checkpoint this direction was compared with the dense Cholesky solve: cosine 1.0000, relative error ≤ 1.2e-5 (T2). Dense solves at every step would have cost 50 s per step instead of 1 s. Converged walks cost about 4 to 5 times a CG 50 walk (26 to 35 s against 7 s for 40 steps on the small anchor).

### Anchors, rows and walks

- **Small anchor** (the round 1/2 default: `tabular.pretrain`, width 64, embedding 16, linear reconstruction and mask heads, 300 steps) on synthetic and breast-cancer, seeds 0 to 4. Splits, steering rows (256 clean + 256 corrupted, fewer on breast-cancer: 114 + 114) and frozen corruption as in F3 (`strong_anchor.load_task`, seed + 42 generator). Held-out metrics use the source hold-out partition (synthetic 400 rows, breast-cancer 57), disjoint from steering; teacher MSE on clean + corrupted hold-out rows.
- **Strong anchor**: the F3 stage 2 recipe for large tables (`s10000_w256_unw_mlp`: width 256, MLP heads, up to 10,000 steps with early stopping), on synthetic, adult and abalone, **seeds 0 to 2 (scouting)**. 86k to 155k parameters. Exact solves by Woodbury on a steering-row subsample (2,560 to 2,960 outputs: 7 to 37 clean and corrupted row pairs), plus converged CG on the full steering set.
- **Walks**: residual steering against the anchor, damping μ = 1e-3, `accept='drift'` unless stated. Regime A: step 0.1, tolerance 1e-3 (the round 1/2 default, run to 40 steps; 20 for the strong anchor). Regime B: step 0.2, tolerance 1e-2 (E2's loose regime). Checkpoints at 10, 20, 40. Solvers: exact, CG 50, CG 12. Controls on the default small cell: `accept='objective'` (the old rule) and a random walk (objective None every step) with the exact solver.
- **Rank sweep**: embedding {16, 64} × preserved outputs {reconstruction + mask, reconstruction only, the first 4 reconstruction columns}. The anchor is always trained on reconstruction + mask; only the preserved function changes. Seeds 0 to 2 (scouting). Sweep cells measure affine, kernel and novelty on up to 600 non-steering rows (hold-out plus pretraining partition) so that affine fits with 65 regressors stay well determined.
- **Probes**: F3's `Prober` (E2 pool design, 10 stratified 50/50 resplits, tuned probe for classification, clipped `tuned_ridge` for regression), anchor against anchor + member. Gains are percentage points (R² × 100 for abalone), mean ± 95 % t-interval over seeds.

### Measures (`projection_audit.py`)

- **Affine R²**: OLS R² of the member embedding on [anchor embedding, 1]. **Kernel R²**: RBF kernel ridge of member on anchor, fitted on half the rows (gamma and alpha by 3-fold CV) and scored on the other half. **Novelty**: `residual_novelty` on held-out rows (1 − ridge R², so it tracks 1 − affine R²).
- **Non-affine fraction** of a change field δz(x): share of its energy not explained by an affine function of z₀(x) over the same rows.
- **Observability** (default small cell, dense eigendecomposition of G): near-null space = eigenvectors with eigenvalue below μ. For each, the change it induces in the embedding (held-out and steering rows) and in each hidden layer (48 held-out rows). "Invisible" = change below 1 % of the RMS change over all parameter directions.
- **Survival**: ‖Pg‖/‖g‖ for residual, logdet, CKA and random gradients, with the exact projection; also the non-affine fraction of the first-order embedding change J_z g and J_z Pg. The novelty objectives are stationary at the anchor (their gradient is zero there), so survival is measured along the exact walk at steps 10, 20 and 40; only the random direction is measured at the anchor.
- **Heads**: singular values of the stacked linear head [reconstruction; mask] (and of its preserved rows in the sweep); for MLP heads, the singular values of the decoder Jacobian ∂output/∂z averaged over 64 rows.

## Results

All tables are in `tables.md` (T1 to T8); the key rows are below.

### 1. Constraint spectrum (T1)

| table | emb | preserved | params | constraints | free emb dims | λmax | eff. rank μ=1e-3 | μ=1e-2 |
|---|---|---|---|---|---|---|---|---|
| synthetic | 16 | rec + mask | 7,224 | 20,480 | 0 | 1.8 | 1,362 | 519 |
| synthetic | 16 | 4 columns | 7,224 | 2,048 | 12 | 6.1 | 586 | 177 |
| synthetic | 64 | rec + mask | 12,264 | 20,480 | 24 | 1.5 | 1,701 | 683 |
| breast-cancer | 16 | rec + mask | 8,204 | 13,680 | 0 | 2.7 | 1,049 | 475 |
| breast-cancer | 64 | 4 columns | 14,204 | 912 | 60 | 7.4 | 364 | 148 |

The spectrum decays fast: the median eigenvalue is about 1e-6, so most of parameter space is near-null at any damping we use. The effective rank is set mostly by the number of preserved outputs per row and only weakly by embedding size. On the strong anchor (Woodbury subsample, T8) the subsample's effective rank is 1,480 to 2,060 of 2,560 to 2,960 constraints at μ = 1e-3, with 86k to 155k parameters, and the full-operator top eigenvalue is 0.4 to 0.8 (synthetic, adult) or 18 to 68 (abalone).

### 2. CG accuracy (T2, T8b)

Small anchor, residual gradient along the exact walk B, mean over 5 seeds (synthetic; breast-cancer is similar):

| step | μ = 1e-3: CG 12 | CG 50 | CG 200 | μ = 1e-2: CG 12 | CG 50 |
|---|---|---|---|---|---|
| 10 | cos 0.895, err 0.55 | 0.9993, 0.037 | 1.0000, 5e-6 | 0.997, 0.077 | 1.0000, 3e-5 |
| 20 | 0.929, 0.47 | 0.998, 0.061 | 1.0000, 2e-5 | 0.997, 0.085 | 1.0000, 2e-4 |
| 40 | 0.857, 0.66 | 0.975, 0.24 | 1.0000, 0.003 | 0.984, 0.19 | 1.0000, 0.007 |

Converged CG (rtol 1e-5) matches the dense solve to relative error ≤ 1.2e-5 at every checkpoint. On the strong anchor at μ = 1e-3, CG 50 against converged CG has relative error 0.1 to 4 % on synthetic and adult; on abalone converged CG needs 587 to 975 iterations and the CG 50 walks run at residual 3.4. Relative damping 1e-3 × λmax converges like fixed 1e-2 on the small anchor (it is 1.5e-3 to 3e-3 there).

**Walk outcomes do not depend on this** (T5, T8c): exact against CG 50, at step 40 of walk B, affine R² 0.134 against 0.127 (synthetic) and 0.643 against 0.622 (breast-cancer); probe gain identical to 0.1 points. CG 12 does change the walk: in regime A it moves the embedding a fifth as far (Δz/z 0.17 against 0.81) and in regime B it drifts 2.5 to 4 times more.

### 3. Survival (T3)

Exact projection, μ = 1e-3, along the exact walk B (mean of steps 10, 20, 40; 5 seeds):

| objective | ‖Pg‖/‖g‖ synthetic | breast-cancer | non-affine share of J_z Pg, synthetic | breast-cancer |
|---|---|---|---|---|
| residual | 0.60 | 0.59 | 0.29 (0.03 to 0.55) | 0.12 |
| logdet | 0.49 | 0.46 | 0.29 | 0.07 |
| CKA | 0.63 | 0.45 | 0.14 | 0.04 |
| random | 0.84 | 0.89 | 0.30 | 0.10 |

Strong anchor at step 20 of walk A: residual 0.47 to 0.54, logdet 0.38 to 0.46, CKA 0.33 to 0.54, random 0.97 to 0.98; non-affine share of the projected change 0.05 to 0.54.

### 4. Observability (T4)

| | synthetic | breast-cancer |
|---|---|---|
| near-null dimension (μ = 1e-3) / parameters | 5,879 / 7,224 | 7,180 / 8,204 |
| near-null directions invisible to the embedding | 0.7 % | 5.3 % |
| invisible to hidden layers 1, 2 | 5.4 % | 5.3 % |
| rank of the near-null → embedding change map | full (1,600 of 1,600) | full (912 of 912) |
| non-affine share of that change, held-out rows | 12.4 % (μ = 1e-2: 25 %) | 4.6 % (7.8 %) |
| non-affine share, steering rows | 9.1 % | 3.7 % |
| Monte Carlo check (32 projected random directions) | 10.0 % | 3.8 % |

The near-null space is large and almost entirely visible in every layer, so it is not a space of parameter symmetries. Its effect on the embedding, however, is overwhelmingly an affine reparametrisation, exactly as the affine-equivalence argument predicts for a full-rank head; the small non-affine part is what soft damping and the gap between steering and held-out rows allow.

### 5. Heads and the collapsed coordinate (T5, T5b, T6)

Exact walk B, 5 seeds, step 10 → 20 → 40: synthetic member head minimum over maximum 0.17 → 0.028 → 0.0003, affine R² 0.97 → 0.59 → 0.13; breast-cancer 0.09 → 0.004 → 0.0002, affine R² 0.99 → 0.86 → 0.64. The random walk keeps the head (0.32 to 0.36) and stays affine (R² ≥ 0.999). Collapse happens with the exact projection, so it is a feature of the soft null space under novelty steering, not CG error. The embedding coordinate that the collapsed head ignores is novel (0.58 to 0.92) but adds nothing to a probe:

| | anchor + collapsed coord | anchor + random coord of member | difference | anchor + whole member |
|---|---|---|---|---|
| synthetic, full | +0.6 ± 0.7 | +0.5 ± 0.7 | +0.0 ± 0.1 | +0.8 ± 0.7 |
| synthetic, 64 | +0.2 ± 0.6 | +0.2 ± 0.6 | −0.1 ± 0.2 | −1.5 ± 0.8 |
| breast-cancer, full | −0.1 ± 0.4 | −0.1 ± 0.4 | +0.0 ± 0.3 | −0.4 ± 0.4 |

### 6. Reachability (T5, T7, T8c)

At step 40, exact projection (affine R² / kernel R² of member on anchor; novelty):

| setting | affine R² | kernel R² | reading |
|---|---|---|---|
| small, emb 16, walk A, synthetic | 0.74 | 0.93 | mostly affine plus nonlinear reparametrisation |
| small, emb 16, walk B, synthetic | 0.13 | 0.68 | head collapse; about a third not recovered |
| small, emb 16, 4 columns, walk A, synthetic | 0.16 | 0.40 | the most new information we found |
| small, emb 64, rec + mask, walk A, synthetic | 0.89 | 0.97 | mostly affine |
| strong, walk B (step 40), synthetic / adult / abalone | 0.09 / 0.28 / 0.30 | 0.88 / 0.85 / 0.97 | nonlinear reparametrisation |

Breast-cancer kernel R² in the default cell is fitted on 28 rows and is not interpretable; the sweep cells (up to 600 rows) give 0.85 to 0.93 for emb 16, rec + mask.

### 7. Rank sweep (T7, 3 seeds, scouting)

Exact walks, step 40, synthetic (breast-cancer in `tables.md`; same pattern, no probe gain in any cell). Preserved MSE, the drift of the preserved outputs on held-out rows, is 0.002 to 0.009 in every cell.

| emb | preserved | free emb dims | first-order non-affine | walk | affine R² | kernel R² | preserved head min/max | gain full | gain 64 |
|---|---|---|---|---|---|---|---|---|---|
| 16 | rec + mask | 0 | 0.12 | A | 0.88 | 0.97 | 0.074 | +1.7 ± 3.3 | −0.4 ± 0.8 |
| 16 | rec + mask | 0 | 0.12 | B | 0.10 | 0.69 | 0.0005 | +1.0 ± 1.5 | −1.5 ± 1.5 |
| 16 | rec only | 0 | 0.09 | A | 0.32 | 0.71 | 0.005 | +0.2 ± 1.2 | −1.1 ± 2.2 |
| 16 | rec only | 0 | 0.09 | B | 0.11 | 0.48 | 0.0009 | +0.3 ± 1.4 | −1.4 ± 1.7 |
| 16 | 4 columns | 12 | 0.10 | A | 0.16 | 0.40 | 0.84 | +2.0 ± 4.6 | −1.3 ± 3.9 |
| 16 | 4 columns | 12 | 0.10 | B | 0.08 | 0.33 | 0.89 | +2.5 ± 2.2 | −1.5 ± 4.6 |
| 64 | rec + mask | 24 | 0.03 | A | 0.89 | 0.97 | 0.093 | +0.9 ± 1.1 | −0.1 ± 2.7 |
| 64 | rec + mask | 24 | 0.03 | B | 0.39 | 0.79 | 0.089 | +0.3 ± 1.2 | −1.9 ± 0.9 |
| 64 | rec only | 44 | 0.02 | A | 0.73 | 0.94 | 0.39 | +0.5 ± 0.5 | −0.8 ± 1.6 |
| 64 | rec only | 44 | 0.02 | B | 0.38 | 0.81 | 0.31 | +0.1 ± 0.7 | −1.4 ± 0.3 |
| 64 | 4 columns | 60 | 0.03 | A | 0.69 | 0.89 | 0.91 | +1.2 ± 0.4 | +0.1 ± 4.1 |
| 64 | 4 columns | 60 | 0.03 | B | 0.40 | 0.76 | 0.90 | +0.8 ± 0.3 | +0.2 ± 3.4 |

- With a full-rank preserved head (emb 16, reconstruction with or without mask), the walk escapes affine equivalence only by collapsing the preserved head (minimum over maximum down to 5e-4 to 9e-4 in walk B).
- With free embedding dimensions (4 columns, or emb 64), the preserved head stays intact and the walk still moves. At emb 16 with 4 columns, it moves into new directions that a kernel fit on the anchor mostly cannot recover (kernel R² 0.33 to 0.40). At emb 64 it stays much more affine, because the 64-wide embedding is a square linear image of the 64-wide last hidden layer: any change through the last layer is affine in z₀, and the first-order non-affine share is only 2 to 3 %.
- Breast-cancer shows the same ordering (4 columns at emb 16: affine R² 0.52 and 0.36, kernel 0.86 and 0.79) and no probe gain in any cell (−0.9 to +0.5 points).
- Synthetic emb 64 with 4 columns gives +1.2 ± 0.4 and +0.8 ± 0.3 at full labels over 3 seeds. That is the only sweep interval above zero, and it needs the full control set before it means anything.


## Verdict

- **Q1, is CG faithful?** At damping 1e-3, CG 50 is faithful near the anchor and drifts from the exact direction as the walk curves (relative error up to 0.24 at step 40); CG 12 never is. Damping 1e-2 with CG 50, or CG 200, is faithful. On the strong anchor it is faithful except on abalone. Walk outcomes are the same with CG 50 and with an exact solve, so round 2 conclusions drawn at CG 50 stand. Conclusions drawn at CG 12 (round 1 defaults) do not describe the null space: CG 12 moves less and drifts more, and part of its probe gain on synthetic comes from that.
- **Q2, effective rank:** 13 to 19 % of parameters are constrained at μ = 1e-3; the near-null space has 6k to 7k dimensions and is almost all visible in the representation.
- **Q3, survival and observability:** 45 to 65 % of a novelty gradient survives; 88 to 96 % of what the near-null space does to the embedding is affine in the anchor.
- **Q4, is affine equivalence or head collapse the whole story at our defaults?** Yes. Members are affine in the anchor until the walk collapses one direction of the member head; the freed coordinate is novel and useless. Hypothesis 1 is supported. Hypothesis 2 (under-solved CG leaves drift-visible features that explain part of the gains) is supported on synthetic: CG 12 gives +3.2 ± 1.4 points with almost no movement, the exact solve +1.5 ± 1.3.
- **Q5, where is real freedom?** Hypothesis 3 is partly supported. Fewer preserved outputs than embedding dimensions (4 columns) gives large, nonlinear, non-collapsing freedom. A wider embedding alone does not, when the backbone is not wider than the embedding: with embedding 64 on a 64-wide backbone, the last layer is square and every change through it is affine in the anchor. MLP heads remove the head-collapse mechanism, but long walks then mostly find nonlinear reparametrisations of the anchor (kernel R² 0.85 to 0.97).
- **Input to K3:** preserve a low-rank output relative to a representation produced by a wider backbone. Probe taps whose width exceeds the preserved rank, and do not make the probed layer the square image of the previous one. Report kernel R² against the anchor (and include a kernel or MLP probe on the anchor as a control), because nonlinear reparametrisation of the anchor is what HNC finds most easily once affine equivalence is broken.
- **No configuration here yet shows a reliable probe gain from one member.** K1 measures freedom, not usefulness; the bank comparisons are for K2, K3 and K5.

## Caveats

- Breast-cancer has only 57 hold-out rows. Its held-out affine and kernel R² in the default cell rest on 57 rows (kernel R² is fitted on 28), so its kernel R² is unreliable; the sweep cells use up to 600 rows instead. No probe claim rests on breast-cancer alone.
- Kernel R² is a lower bound on how much of the member is a nonlinear function of the anchor (one RBF kernel, a small grid); "new information" is therefore at most 1 − kernel R², not exactly that.
- The strong anchor and the rank sweep are scouting runs (3 seeds). Strong-anchor exact solves are on a row subsample (Woodbury) or by converged CG; there is no dense solve for 10⁵ parameters.
- Hidden-layer non-affine fractions use 48 rows for 64-wide layers, so an affine map fits them exactly; the hidden-layer rows of T4 report visibility only.
- Probe gains here are a single member against the anchor, with no independent, wider or random-bank control beyond the random walk on the small anchor. They are diagnostics, not bank claims.
- Several pool workers were killed for lack of memory (dense 13k × 13k matrices in the 64-wide cells), and the environment restarted once; every affected unit was rerun from scratch, and unit files are written only on completion, so no unit is partial.

## Notes for the README

- Add to `core.py` documentation: `projection='exact'` (dense G, Cholesky; up to about 2e4 parameters) and `projection='woodbury'` (row subsample, output space) for `continuation_step`, plus `gauss_newton_matrix`, `exact_soft_project`, `output_kernel` and `woodbury_soft_project`. Defaults unchanged.
- New module `projection_audit.py` with `representation_freedom_report` (the round 3b standard walk diagnostics) and `TabularTaps`; later experiments should import it.
- Solver guidance: CG 50 at damping 1e-3 is accurate near the anchor but not after 20 to 40 loose steps; use damping 1e-2 with CG 50, or CG 200, or run CG to a residual (about 200 to 270 iterations on the small anchor, 100 to 190 on the strong anchor for synthetic and adult, 600 to 1,000 on abalone). Walk outcomes did not change between CG 50 and exact in any cell tested.
- Mechanism: with full-column-rank linear heads, 88 to 96 % of near-null motion in the embedding is affine in the anchor. Novelty steering escapes by collapsing one head direction; the freed coordinate is novel but adds no probe information. Members built with an exact projection never gave a reliable probe gain over the anchor.
- Freedom appears when fewer outputs are preserved than the probed representation's dimension and that representation is not a square linear image of the previous layer. MLP heads give nonlinear reparametrisations (kernel R² 0.85 to 0.97). Report kernel R² against the anchor in future walks.
