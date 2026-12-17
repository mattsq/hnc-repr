# R6: null-space tangent features

**Question** (Codex proposal, section 7). Instead of walking many HNC steps and keeping whole members, take a parameter direction `v` that leaves the source function unchanged to first order (`J_f v ≈ 0`) and use the first-order change of the representation along it, `r_v(x) = J_z(x) v`, as new features. Is a small bank of these "null-space tangent features" a cheap way to recover information that the anchor discards, and does the useful information really live in source-insensitive directions?

## Answer in plain language

**No. Null-space tangent features are cheap, but they never beat the free baselines, and whether the null space even holds the useful information depends on what the source function is.**

1. **They lose to free baselines everywhere.** Adding the raw columns, the anchor's own first layer, or an untrained random encoder to the anchor recovers much more than any tangent bank. In K2's latent-factor world at 64 labels, the anchor plus raw columns gains +86 to +89 R² points on s2 and s3 and +69 accuracy points on s4; the best tangent bank gains +55 to +62 on s2/s3 and +32 on s4. At full labels the gap is 5 to 8 points on s2, s3 and s4. On the interaction s2·s3, the anchor's first layer gains +64 and the best tangent bank +27. On the three real tables, null-space tangent banks always trail anchor + raw. The one exception to "tangents lose" is not a null-space feature: on synthetic at full labels, the *unprojected* reconstruction gradient beats anchor + raw by +1.6 ± 0.6. It still only ties the anchor's own first layer (+0.3 ± 3.3).
2. **One tangent step recovers part of what a full HNC walk does, not all of it.** The null-projected gradient of R4's reconstruction objective (the first step of a reconstruction-steered walk) gets roughly 60–70 % of a 50-step reconstruction walk bank's gain in the K2 world at 64 labels (s3: +55 versus +79; s4: +32 versus +60). It is about 200 times cheaper to build once the sensitivity spectrum exists (3 s versus about 11 min per seed), but the walk bank itself already loses to anchor + raw.
3. **"Is the useful information in source-insensitive directions?" Only when the source task differs from the task that discards it.**
   - **K2 world** (source is a supervised s1 classifier, which throws away s2, s3, s4): random directions restricted to the null space give much better features than random directions restricted to the source-sensitive subspace (s3 at full labels +26 ± 26; s2 +36 and s2·s3 +47, both with very wide intervals). Here the sensitive subspace mostly re-encodes s1, which the anchor already has.
   - **Real tables** (source is VIME reconstruction of the inputs): the opposite. Removing source-sensitive directions *removes* the useful information. On synthetic at full labels, null-projected random tangents are 5.2 ± 2.0 points worse than unprojected ones and 5.5 ± 0.7 worse than sensitive-only ones; the null-projected reconstruction gradient is 7.3 ± 2.6 worse than the plain gradient. California-housing and abalone point the same way with wider intervals. The cutoff sweep shows it directly: removing only the top ~400 of 7,000 directions keeps the gain (+6.0 on synthetic), removing ~2,400 loses most of it (+1.2), removing ~5,600 loses all of it (+0.2). A reconstruction source is sensitive to exactly the input information we want back.
4. **Projection makes no difference to unprojected random tangents in the K2 world** (null − unprojected: s2 +0.8, s3 +1.1 ± 1.0, s2·s3 0.0, s4 +0.6 at full labels), because 85 % of a random direction's norm already lies in the null space. Projection does matter for gradients, which lie 85–89 % in the sensitive subspace. In K2 the null-projected gradients are better at full labels (s3 +8.5, s2·s3 +18.1, wide intervals), and on real tables they are worse (point 3).
5. **The first-order null space does not hold exactly on new rows.** In the K2 world, an exact null-space direction for the 1,024 steering rows still moves held-out outputs at 6 % of a random direction's rate (`|J_f v|²` 1.7e-3 versus 2.8e-2). On real tables it is 0.3 to 1.3 % at the main cutoff.

**Implication for the project.** This is a cheap negative result. Tangent features tell us something about geometry: in K2, source-insensitive directions do carry the discarded factors. But they are not a competitive feature source, because the same information is available for free from the inputs. That matches R5: future HNC work needs discards that the inputs cannot recover for free. A tangent bank is a quick screening tool for that question in a new setting: about three minutes per anchor, compared with hours for walks.

## Setup

Code: `hnc_repr/tangent_features.py` (sensitivity spectrum, direction makers, `tangent_features`), driver `hnc_repr/experiments/tangent_features.py` (`walks | features | probe | analyze`), tables `hnc_repr/experiments/tangent_report.py`, tests `tests/test_tangent_features.py`. Generated tables with 95 % intervals: [`tables.md`](tables.md); per-seed values: `summary.json`; raw scores per resplit: `raw/`.

**Source sensitivity.** At the anchor, the Gauss–Newton geometry of the preserved outputs is eigendecomposed exactly. In K2 this uses the 4,096 × 4,096 output-space kernel `J_f J_fᵀ` (223,556 parameters; about 3 minutes). On the small real-table anchor it uses the parameter-space matrix `J_fᵀ J_f` (about 7,000 parameters, about 2 minutes). A direction's "sensitive" part is its projection onto the eigen-directions with eigenvalue above `cutoff × λ_max`, and its "null" part is the rest. Main cutoff: 0 in K2 (the exact null space of all 4,096 preserved outputs); 1e-4 on real tables, which have more preserved outputs than parameters, so no exact null space exists. Sweeps over 1e-2, 1e-4 and 1e-6 (and 0 in K2) are in `tables.md`.

**Directions** (banks of 3 unit directions each, so 3 × representation width features: 192 in K2, 48 on real tables):

| family | direction |
|---|---|
| `rand` / `rand_null` / `rand_row` | isotropic random; its null part; its sensitive part |
| `lowrank` / `lowrank_null` | rank-one update of every weight matrix (random low-rank adapter tangent); its null part |
| `grad_recon` / `grad_recon_null` | gradient of R4's label-free reconstruction objective (cross-fitted ridge R² of the raw steering columns residualised on the anchor), one column group per direction; its null part (the first step of a reconstruction walk) |
| `grad_aux` / `grad_aux_null` | K2 only: gradient of the readout of s2, s3, s4 on the steering rows (auxiliary labels on steering rows only, never on probe rows); its null part |

**Baselines and references.** `A` (anchor), `A+raw`, `A+first` (first hidden layer), `A+rand_encoder` (untrained encoder of the same family, width matched to the bank), and HNC walk banks of 3 members. In K2 these come from R4's driver: random and `recon_resid` banks, 50 steps, checkpoints 10 and 50, as whole members (`walk__`) and as member-minus-anchor differences (`walkdiff__`). On real tables: 20-step random (step 1.0) and reconstruction (step 0.2) walks, drift acceptance at 1 % of output variance.

**Worlds.**
- **K2 latent-factor world:** supervised source anchor A (TapNet 4 × 256, 64-d representation, source logits for the quartile of s1 on 1,024 steering rows); tasks s2, s3, s2·s3 (regression) and s4 (4 classes) on 1,800 probe-pool rows; seeds 0–2.
- **Real tables:** synthetic, california-housing and abalone with the small round 1–2 VIME anchor (`tabular.pretrain` 64/16, 300 steps; R5 showed it discards information on these tables). The preserved outputs are the reconstruction and mask heads on 256 clean + 256 corrupted steering rows; seeds 0–2.

**Probes.** The R5 linear protocol: for `A+X`, the anchor-centred weighted readout (anchor weight 1, extra-block weight tuned over {0, 0.25, 0.5, 1, 2, 4} jointly with the penalty, nested CV on labelled rows; logistic for classification, clipped ridge for regression). Budgets are 16 and 64 labels and full (half the pool), on 10 paired resplits. Differences are paired within seed, then reported as mean ± 95 % t half-width over 3 seeds. Points are accuracy or R² × 100. At 16 labels, regression R² is often strongly negative and noisy (weight tuning overfits), so read 64 and full.

## Key numbers (gain over the anchor, mean of 3 seeds)

K2 world, 64 labels / full:

| set | s2 | s3 | s2·s3 | s4 |
|---|---|---|---|---|
| `A` level | −2.6 / 40.1 | 0.7 / 48.0 | −3.8 / 7.9 | 27.0 / 83.8 |
| `A+raw` | +88.5 / +50.5 | +85.7 / +43.4 | −0.7 / +8.3 | +68.9 / +15.5 |
| `A+first` | +87.0 / +51.2 | +84.3 / +44.2 | +24.9 / +63.6 | +67.9 / +15.4 |
| `A+rand_encoder` | +81.9 / +50.1 | +81.2 / +43.0 | +14.7 / +57.5 | +62.5 / +14.4 |
| `A+tan__rand` | +16.7 / +37.2 | +3.8 / +31.7 | −1.9 / +26.5 | +12.3 / +9.3 |
| `A+tan__rand_null` | +10.6 / +38.0 | +15.1 / +32.8 | −8.9 / +26.5 | +1.2 / +9.9 |
| `A+tan__rand_row` | +11.2 / +1.8 | −6.5 / +6.8 | −0.6 / −20.3 | +12.4 / +6.8 |
| `A+tan__lowrank_null` | −3.6 / +19.3 | +0.3 / +17.3 | −18.4 / −6.0 | +0.9 / +6.7 |
| `A+tan__grad_recon_null` | +56.4 / +40.9 | +55.3 / +35.5 | −3.6 / +0.4 | +32.0 / +10.8 |
| `A+tan__grad_aux_null` | +61.6 / +43.0 | +47.0 / +38.3 | −1.0 / +17.2 | +21.4 / +10.2 |
| `A+walk__recon_resid_bank@50` | +79.5 / +48.1 | +78.9 / +41.4 | −15.9 / +12.4 | +60.0 / +13.7 |
| `A+walkdiff__recon_resid_bank@50` | +74.5 / +48.9 | +70.7 / +41.9 | −4.5 / +33.4 | +27.6 / +12.9 |

Real tables, full labels (64 labels in `tables.md`; no tangent set gains at 16 or 64):

| set | synthetic | california-housing | abalone |
|---|---|---|---|
| `A` level | 71.9 | 63.9 | 50.4 |
| `A+raw` | +6.3 | +5.4 | +4.2 |
| `A+rand_encoder` | +4.5 | +5.8 | +4.1 |
| `A+tan__rand` | +6.4 | +5.9 | +3.2 |
| `A+tan__rand_row` | +6.7 | +5.2 | +3.4 |
| `A+tan__rand_null` | +1.2 | +3.3 | +2.6 |
| `A+tan__grad_recon` | +7.9 | +3.4 | −4.3 |
| `A+tan__grad_recon_null` | +0.6 | −0.6 | −14.2 |
| `A+walk__recon_resid` | +7.8 | +1.8 | −0.7 |

**Cost per seed:** sensitivity spectrum 195 s (K2) and 105–220 s (tables, including the walks); all tangent banks together 3 s. K2 walk banks (from R4's driver) take about 11 minutes per bank of 3 on one core.

## Caveats

- 3 seeds. Many K2 intervals are wide (several ±20 to ±100 at 16 and 64 labels) because the weighted readout sometimes picks a non-zero extra weight that hurts. Conclusions rely on the large, consistent gaps (free baselines versus tangents) and on the synthetic-table null-projection losses, which have tight intervals.
- Only linear probes. Banks are fixed at 3 directions; no search over bank size or direction choice beyond the families above.
- On real tables, the main cutoff (1e-4) is a choice. The sweep shows the conclusion does not depend on it: the more sensitive directions are removed, the less the features help.
