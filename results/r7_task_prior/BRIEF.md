# hnc-repr round 7: Task-Aligned Representation Learning (T1-T6)

Source: Codex proposal pasted by Matt on 2026-12-17 ("move from exploring the solution space of a pretrained network to learning the space of tasks its representations can support"). Matt asked to try the experiments; rounds start without further sign-off.

Hypothesis: low-label transfer improves when a representation's effective dimensionality and geometry are optimised for a distribution of plausible downstream tasks, rather than for reconstruction, invariance or diversity alone.

## Shared setting (all T experiments)

- World: the R6 latent-reuse world (`hnc_repr/reuse_world.py`), `centre` config (high nonlinearity, high relatedness), d = 16, seeds 0-2, unless the brief says otherwise. Anchor = `latent_factors.TapNet` pretrained on the 6 source tasks (100k rows, 8000 steps), saved at `latent_reuse.net_path(world, seed, rep, 'anchor')` under the git-ignored `runs/r6_latent_reuse/`. Each thread retrains the anchors it needs (about 75 s each) and checks `source_test_r2` against `results/r6_latent_reuse/gate/*.json`.
- Labels an adaptation or prior may use: the 4,000 aux rows (6 aux tasks; extra aux tasks may be generated from the latents with `reuse_world._task_bank`, same latent weights, a fresh RNG) and the 1,000 aux validation rows. Target labels: 16/32/64/128 from the 2,000 pool rows, plus the full pool; evaluation on the 5,000 test rows; 20 resplits per budget, drawn as in `reuse_world.ridge_probe_scores` (RNG 90000 + seed) so subsets match R6.
- Memory: compact the world to the 12k evaluation rows (`latent_reuse.compact`) before computing features; full 120k-row features OOM-killed R6 jobs.
- Probe protocol: ridge probe with the penalty chosen by leave-one-out on the labelled rows only. Target labels never select a prior, a checkpoint or an adapter.
- Reference numbers to beat (R6 `centre_d16_k10`, mean of 3 seeds, target R2 at 16 / 32 / 64 / 128 / full):
  - anchor embedding (16): -0.04 / 0.08 / 0.16 / 0.21 / 0.27
  - anchor full layers (1040, ridge): 0.08 / 0.25 / 0.36 / 0.45 / 0.61
  - frozen linear bottleneck on layers (16, trained on aux): 0.29 / 0.39 / 0.44 / 0.46 / 0.50
  - frozen MLP adapter (16): 0.28 / 0.38 / 0.44 / 0.48 / 0.52
  - best fine-tuning control at <= 1% source drift (aug. Lagrangian): 0.15 / 0.37 / 0.46 / 0.50 / 0.55
  - HNC at <= 1% drift: 0.09 / 0.33 / 0.42 / 0.46 / 0.51
  - oracle (pretrained on target tasks, gate only): 0.62 / 0.74 / 0.79 / 0.81 / 0.83
- File ownership: no thread edits `reuse_world.py`, `adaptation.py`, `experiments/latent_reuse.py`, README, EXPERIMENTS.md or the synthesis report; the integration merge does. Each thread adds new files only, under its own names below. Each opens a draft PR from its own branch off main.

## T1. Task covariance prior (thread "Test learned task-covariance probe prior")

Question: can auxiliary readout directions improve frozen few-shot probes, with no network training?

- Features: the anchor's frozen intermediate layers (1040 dims; also the 16-dim embedding and raw columns as cheap extras).
- Fit ridge readouts of the aux tasks on the aux rows. Prior on target probe weights: w ~ N(0, Sigma_alpha), Sigma_alpha = (1 - alpha) I + alpha Sigma_aux, Sigma_aux the normalised second moment of the aux coefficient vectors, in whitened coordinates (and, as a variant, standardised coordinates). Equivalent kernel: K = (1 - alpha) K_base + alpha K_aux, where K_aux is the inner product of the aux readouts' predictions. Generalised ridge = kernel ridge with that kernel.
- alpha and the ridge penalty chosen per task by leave-one-out on the labelled rows (nested inside the outer test evaluation); also report fixed-alpha curves.
- Number of aux tasks: the world's 6, plus 24 and 96 generated tasks on the same latent set.
- Compare: ridge (standardised and whitened), PCA + ridge (k by LOO), frozen bottleneck and adapter, R6's best fine-tuning control (aug. Lagrangian / distillation at <= 1% drift), all under the same probe.
- Files: `hnc_repr/task_prior.py`, `hnc_repr/experiments/task_prior.py`, `tests/test_task_prior.py`, `results/r7_task_prior/`.

## T2. Episodic few-shot bottleneck (sister thread)

Question: does explicitly optimising few-shot validation loss beat the ordinary frozen adapter?

- Adapter on frozen anchor layers (linear and small MLP, d = 16, also d = 32/64). Episodes: sample an aux task (6 world aux tasks plus generated ones), a support set of k rows (k drawn from 8/16/32/64/128) and a query set; fit a differentiable closed-form ridge probe on the support embedding (penalty learned or LOO-selected); loss = query MSE; backprop into the adapter. Use only the 4,000 aux rows; select checkpoints on the aux validation rows with episodic few-shot loss.
- Controls: the ordinary frozen bottleneck / adapter (regression on aux labels), the T1 task prior, and the same adapter trained episodically with a single fixed k. Then, only if the adapter fails, unfreeze the encoder with a drift penalty.
- Files: `hnc_repr/episodic.py`, `hnc_repr/experiments/episodic_adapter.py`, `tests/test_episodic.py`, `results/r7_episodic/`.

## T3. Residual feature banks (sister thread)

Question: does sequentially explaining auxiliary prediction residuals beat a single wider adapter?

- Bank 1 = the frozen bottleneck (or anchor embedding). Compute out-of-fold residuals of every aux task from the current bank (cross-fitted ridge on the aux rows). Train the next small adapter on frozen anchor layers to make the residuals linearly accessible, with a penalty or a task-sharing constraint so a member must explain residual structure shared across several tasks (for example: adapter output dim smaller than the number of aux tasks, many generated aux tasks). Repeat for 3-4 members.
- Controls at equal total dimension and equal training compute: one wider adapter (d = 16 x members), independently seeded adapters, and the T1 prior.
- Files: `hnc_repr/residual_banks.py`, `hnc_repr/experiments/residual_banks.py`, `tests/test_residual_banks.py`, `results/r7_residual_banks/`.

## T4. Task relatedness (owned by the T1 thread)

Question: how fast do gains vanish as auxiliary and target tasks become unrelated, and does nested selection protect against a harmful prior?

- Keep the target tasks of the centre world (latents u5-u8). Generate aux banks on latent sets with overlap 4, 3, 2, 1, 0 of the 4 target latents (the rest from the source latents u1-u4), plus two extremes: pure-noise aux labels (should give alpha ~ 0 and no loss) and an "oracle prior" built from the target functions themselves on the aux rows (upper bound). Also run R6's `lowrel` world with its own aux tasks.
- Report T1's gain over ridge and the selected alpha against overlap, and a relatedness index (full-label R2 of targets from aux predictions). Apply the same sweep to T2 and T3 methods if they show gains.

## T5. Pseudo-task generation (not started)

Can a useful task prior come without external labels? Candidate pseudo-tasks: masked-column prediction, random projections of the anchor's own outputs, cluster indicators, random smooth functions of the anchor layers. Build the T1 prior (and the T2 episodes) from them and compare with aux-label priors.

## T6. Real-table transfer (not started)

Do the gains persist outside the controlled world? Use tables with many related columns or tasks (for example california-housing, adult, diamonds, abalone in `data/manifests`), hold out one column as the few-label target and use other columns as auxiliary tasks; compare with raw ridge and the R4 baselines.

## Order

T1 and T4 first (minutes of compute), with T2 and T3 in parallel. T5 and T6 only after one of T1-T3 shows a gain over both ridge on the anchor layers and the frozen bottleneck at some budget.
