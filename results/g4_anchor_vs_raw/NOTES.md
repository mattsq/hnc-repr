# G4 (anchor vs raw linear): stopped early

Stopped on request on 2026-12-15, before stage 1 ran, because round 3 is being redesigned. No pull request was opened.

## What exists on this branch

- `hnc_repr/anchor_recipes.py` (new, no existing file edited, no tests yet):
  - `vime` recipes: F3's selected recipe (`pretrain_strong`, width 256, MLP heads) at embedding 16, 32, 64, 128.
  - `scarf` recipes: `ContrastiveEncoder` (TabularEncoder backbone plus a SCARF projection head, L2-normalised output; keeps the `forward(x) -> (output, z)` contract) and `pretrain_contrastive` (InfoNCE, corruption 0.6, temperature 1, batch 128, the paper's defaults from arXiv:2106.15147; same AdamW, schedule and early stopping as `pretrain_strong`, validation on frozen InfoNCE pairs).
  - `random` floor: F3's architecture at its random initialisation.
  - `preserved_rows` (the clean and corrupted rows whose outputs HNC would preserve) and `linear_decodability` (a label-free score for choosing between recipe families).
- No driver, no tests, no stage 1 or stage 2 results.

## Scouting only (seed 0, one split set, not evidence)

Probe protocol v2 (tuned ridge with clipping for regression, tuned logistic probe for classification), full labels:

| table | raw | scarf e16 | scarf e64 | random e64 (untrained) |
|---|---|---|---|---|
| california-housing (R²) | 0.678 | 0.635 | 0.624 | 0.706 |
| wine (accuracy) | 0.956 | 0.967 | 0.970 | 0.952 |

- On california-housing, SCARF stopped at about 7,600 to 9,300 steps (about 72 s per run) and was below raw. The untrained 64-dimensional random encoder was above raw. If this holds over seeds, a random nonlinear feature map is a necessary floor for any "anchor beats raw" claim.
- Probing is cheap (about 0.3 to 7 s per bank per table and seed), so the cost of G4 is dominated by pretraining.

## Design notes for a redesign

- SSL validation losses are not comparable across families, or across VIME embedding sizes, so a label-free selection rule must be fixed in advance. The rule planned here: within each family, select by its own validation loss; between families, select by hold-out linear decodability of the input from z.
- The regression probe (`tuned_ridge`) uses block scaling, not total-variance scaling, so the raw + anchor concatenation weights its two blocks differently from the classification probe.
