# hnc-repr round 6: a deliberately favourable latent-reuse world (R6)

Source: Codex proposal pasted by Matt on 2026-12-16 (sections 2 to 6 and 8). Section 7 (null-space tangent features) is a separate thread. Branch `claude/project-thread-h5cjo0`, new files only (`hnc_repr/reuse_world.py`, `hnc_repr/adaptation.py`, `hnc_repr/experiments/latent_reuse.py`, `tests/test_latent_reuse.py`, `results/r6_latent_reuse/`). Do not touch `aircraft.py` or the alignment thread's files.

## Question

Not "can HNC be useful" (K2 and R4 already showed that), but "does HNC have a comparative advantage over other ways of modifying a pretrained network", in a world built around its strengths. Success (Codex's demanding criterion): HNC beats a properly tuned distillation or constrained-optimisation control at matched realised source drift, matched construction compute and matched representation size, on downstream tasks whose labels never touch the adaptation.

## World

- 8 independent latent factors u, 8 correlated nuisance factors v (random factor-model covariance, independent of u).
- 128 observed columns = fixed random tanh network of [u, v] (nonlinearity knob: depth and gain), plus per-column measurement noise.
- Every task is a fixed random small tanh network of a weighted subset of u, standardised.
  - Source: 6 tasks, weight 1 on u1-u4 and a weak weight on u5-u8. 100,000 labelled rows. Pretraining only.
  - Auxiliary: 6 tasks on the aux latent set. 5,000 labelled rows (4,000 adapt, 1,000 validation). Used by every adaptation method.
  - Target: 8 tasks on the target latent set, different random functions. 16 to 128 labels, evaluation only.
  - Relatedness knob: high = aux and targets both on u5-u8; low = aux on u7-u8, targets on u5-u6.
- Network: TapNet (4 GELU layers of 256, then a d-dimensional embedding, linear head to the 6 source outputs). d is the exported embedding budget (default 16; budget test 8/16/32/64).
- Curvature-anisotropy knob kappa: the preserved function is the source outputs scaled geometrically from kappa^-1/2 to kappa^1/2 (kappa = 1, 10, 100). Every method's drift metric and distillation penalty uses the same scaled outputs.

## Gate (run first; adjust the world and report if it fails)

On target tasks at 16 to 128 labels with a ridge probe:
1. Raw columns, random ReLU features of raw (512) and raw + random are well below the best anchor-derived representation (pretrained computation is valuable).
2. The anchor's own d-dim embedding is well below a reference that shows achievable headroom (a network of the same size jointly pretrained on source + targets with many labels, used only here).
3. Report whether the anchor's full intermediate representation closes the gap (if it does, information is already linearly accessible).

## Methods (all get the same anchor, the same 4,000 aux rows and the same evaluation)

Main comparison at the same exported size d:
- anchor (unchanged)
- HNC aux steering: continuation walk, objective = cross-fitted ridge readout of the aux tasks from the embedding, preserved function = scaled source outputs on the aux rows, accept on drift, checkpoints along the walk
- HNC without curvature (raw aux gradient plus the same restoration): isolates the value of the curvature projection
- aux fine-tuning (no preservation)
- fine-tuning with a distillation penalty, lambda swept
- augmented Lagrangian (min aux loss s.t. drift <= eps), one run per drift threshold
- joint multitask pretraining from scratch (source 100k + aux)
- learned linear bottleneck and nonlinear adapter on frozen anchor layers (exact preservation; extra inference branch)
References over budget: raw, random features, anchor + raw + random, anchor's full intermediate representation, anchor + independent anchor, anchor + adapter.

Selection: for each method and drift threshold (strict / moderate / loose, relative drift on validation rows), pick the candidate (checkpoint or hyperparameter) with the best aux validation readout among those within the threshold. Target labels never select anything. Report target R2 at 16/32/64/128 labels, test drift, and wall time.

## Grid (one factor at a time around a favourable centre)

Centre: high nonlinearity, high relatedness, kappa 10, d 16, 3 seeds. Variations: kappa 1 and 100; low nonlinearity; low relatedness; d 8/32/64. Look for a regime transition (HNC overtaking the controls as preservation tightens and anisotropy grows).
