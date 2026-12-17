# Aircraft cruise-setting test: does HNC help recover a hidden cruise setting?

**Short answer: no, in both the original design and the rerun with true airspeed as an encoder input (next section).** On a simulated fleet, the HNC banks (label-free novelty walks and few-label steered walks from an anchor pretrained to predict true airspeed and fuel flow) never beat the anchor alone. Every one of them sits far below a plain classifier on the raw six sensor columns. With 1000 labels, a linear probe on the raw six columns gets 94.0 % and a small MLP gets 96.3 %. The anchor gets 75.5 %, and anchor plus any HNC bank gets 73.8 to 76.2 %. The setting is nearly identifiable from the raw columns, as expected, so this problem never needed representation expansion. The anchor also never sees TAS or fuel flow as inputs (they are its targets), so the most informative measurements are outside anything HNC can move.

## Rerun: encoders that see true airspeed (added after Matt's question)

Matt asked whether the representation task was the wrong way around. It was, for this goal. The original anchor took the four conditions and predicted TAS and fuel flow, so the measured TAS, which carries most of the setting, never entered the representation. Two more anchors take TAS as an input:

* **`ff5`**: predicts fuel flow from the other five columns (temperature, altitude, weight, thrust level, TAS). Fuel-flow test R² is about 0.98.
* **`mask6`**: VIME-style masked reconstruction of all six columns (30 % of cells corrupted). Per-column reconstruction R² is 0.89 to 0.99.

Everything else is the same: architecture, solver, 100-step members, 5 fleets and the same controls. Labels are 64 and 1000. The steered walks use the phase-0 labels of their own budget (64 or 1000). The drift-matched random walks matched the residual bank's drift on `ff5`. On `mask6` they reached about 80 % of it within the 250-step cap. Tables are in [ff5/tables.md](ff5/tables.md) and [mask6/tables.md](mask6/tables.md).

| features (tuned logistic unless noted) | ff5, 64 | ff5, 1000 | mask6, 64 | mask6, 1000 |
|---|---|---|---|---|
| anchor | 42.0 ± 4.0 | 87.8 ± 1.9 | 78.5 ± 4.8 | 94.0 ± 0.7 |
| anchor + residual bank (label-free HNC) | 41.0 ± 4.7 | 87.4 ± 2.4 | 60.3 ± 5.3 | 93.1 ± 0.5 |
| anchor + steered member (few-label HNC)* | 91.1 ± 2.7 | 96.3 ± 0.4 | 89.2 ± 3.2 | 95.8 ± 0.5 |
| anchor + drift-matched random bank | 66.4 ± 3.6 | 93.3 ± 0.5 | 72.8 ± 4.5 | 93.9 ± 0.5 |
| anchor + 3 independent anchors | 45.2 ± 8.1 | 91.6 ± 0.8 | 79.8 ± 4.6 | 94.5 ± 0.6 |
| anchor + its first layer (discard gate) | 85.0 ± 2.1 | 96.0 ± 0.7 | 84.6 ± 3.5 | 95.8 ± 0.6 |
| anchor + untrained net on its inputs (gate control) | 76.1 ± 7.8 | 95.0 ± 0.7 | 76.2 ± 3.6 | 94.6 ± 0.8 |
| anchor + raw six | 83.8 ± 3.3 | 95.2 ± 0.7 | 80.7 ± 4.8 | 95.0 ± 0.9 |
| raw six (linear) | 88.2 ± 2.4 | 94.0 ± 0.8 | 88.2 ± 2.4 | 94.0 ± 0.8 |
| **MLP on raw six** | **90.1 ± 2.5** | **96.3 ± 0.7** | **90.1 ± 2.5** | **96.3 ± 0.7** |

\* Phase 0 only (the labels the walk was steered on). The other rows average three label phases. The paired phase-0 differences below are the fair comparison.

Steered member minus each control, the same phase-0 labels, paired over 5 fleets (percentage points):

| | ff5, 64 | ff5, 1000 | mask6, 64 | mask6, 1000 |
|---|---|---|---|---|
| − anchor | +50.8 ± 8.4 | +8.6 ± 3.2 | +8.3 ± 3.5 | +2.1 ± 0.3 |
| − drift-matched random bank | +23.7 ± 3.0 | +3.1 ± 0.5 | +14.5 ± 8.7 | +2.0 ± 0.8 |
| − anchor + first layer | +4.7 ± 2.7 | +0.5 ± 0.5 | +3.3 ± 2.3 | +0.3 ± 0.2 |
| − raw six (linear) | +1.7 ± 1.4 | +2.4 ± 0.6 | −0.3 ± 3.7 | +2.0 ± 0.7 |
| **− MLP on raw six** | **−0.2 ± 0.8** | **+0.2 ± 0.8** | **−2.2 ± 2.6** | **−0.3 ± 0.7** |

### What the rerun shows

1. **Label-free HNC still does not help.** The residual-novelty bank ties the anchor on `ff5` and loses 1 to 18 points on `mask6`. With TAS inside the representation, the walk still finds directions that carry no setting information (CKA to the anchor about 0.02).
2. **Few-label steered HNC now gives large gains over the anchor, but only by learning from the labels.** On `ff5` at 64 labels, it reaches 91 % against 42 % for the anchor and 66 % for the drift-matched random bank. That gain is real against every unsupervised control, and it beats the linear probe on the raw columns by 1.7 to 2.4 points.
3. **It does not beat a plain classifier.** A small MLP trained directly on the raw six columns with the same labels ties the steered member in every cell (−2.2 to +0.2 points, all within noise). The steered walk is a constrained way of fitting a nonlinear classifier to the labels, and an unconstrained one does as well. The constraint (keep predicting fuel flow, or keep reconstructing) neither helps nor hurts.
4. **The discard gate finds something this time**, mostly on `ff5`. The anchor + first layer beats the anchor by 8 points at 1000 labels and 43 at 64. Fuel-flow pretraining throws away most of the TAS-given-conditions signal, and the input layer still has it. That signal is recoverable for free, from the first layer or from the raw columns, which is why steering only matches the free baselines.

**Rerun verdict:** having the encoder see TAS fixes the original design flaw. HNC still does not earn its cost here. Label-free walks hurt, and label-steered walks only match a small MLP on the six raw columns.

## The original setting

There is no real aircraft data here. `hnc_repr/aircraft.py` is a toy but physically shaped simulator of an A320-class twinjet in cruise:

* **Conditions** (per row): static air temperature (ISA plus a per-flight deviation), pressure altitude (FL300 to FL380 with step climbs), gross weight (56 to 76 t at the start of cruise, decreasing with fuel burn) and thrust level (percent of maximum cruise thrust).
* **Outputs**: true airspeed and fuel flow.
* **Physics**: lift equals weight; drag polar `CD0 + K CL²` plus Korn-style wave drag; thrust lapse with pressure and Mach and a hot-day loss; TSFC rises with Mach and sqrt(theta).
* **Hidden setting**: one of four per flight (prior 20 / 35 / 30 / 15 %), placed **evenly in Mach** between the max-range Mach (maximum specific range at the current weight, altitude and temperature) and a high-speed Mach (where specific range has dropped to 93 % of the maximum, capped at M 0.83). The target Mach therefore moves with weight and altitude. The setting is the position on the curve, not a fixed speed.
* **Noise**: autothrottle Mach hold ±0.004, about 2 % thrust transients that fuel flow follows, a per-tail engine deterioration of 0 to 5 % (a hidden nuisance), and sensor noise on every column.

**How "equidistant labels" is read here**: the labels are taken at evenly spaced times through a labelled period of flights (about 1000 of the roughly 10,800 rows in that period). The settings themselves are also evenly spaced along the curve. All probes are scored on 6000 rows from flights that are neither in pretraining nor in the labelled period. Label budgets are 64, 256 and 1000, with 3 label phases each. There are 5 seeds, each a freshly simulated fleet of 2400 flights.

## What was run

* **Anchor**: a 4-block MLP (`TapNet`, width 128, 32-dimensional representation) trained for 4000 steps to predict standardised TAS and fuel flow from the four conditions, on about 50,000 unlabelled rows. Test R² is about 0.93 for TAS and 0.98 for fuel flow.
* **HNC walks** preserve the anchor's two outputs on 1024 steering rows. They use the K2 solver (relative damping 1e-3, Jacobi CG 50, step 2.0, tolerance 5e-2) for 100 steps, and the 100-step endpoint is the member (fixed in advance):
  * `residual`: label-free novelty against the anchor and the earlier members (3 members);
  * `steer_l1000`, `steer_l256`: few-label steering, a cross-fitted ridge readout of the setting on the labelled rows of that budget (1 member each, probed at that budget, phase 0);
  * `random`: projected random directions at the same step (3 members);
  * `random_matched`: random directions at 10x step, stopped once held-out drift reaches the residual bank's drift. Three fleets matched. On the other two, the walks reached 60 to 70 % of the target within the 400-step cap.
* **Controls**: anchor alone; the anchor's own four inputs (`in4`); the raw six columns (`raw6`); an untrained network on raw6 (`rand6`); anchor + raw6; anchor + 3 independently trained anchors; and anchor + raw6 + (measured minus predicted TAS and fuel flow).
* **Direct classifiers on labels**: a tuned MLP and tuned gradient boosting on raw6 (and on anchor + raw6).
* **PR #22 discard gate**: `A` vs `A+in4` vs `A+first` vs `A+rand4` (untrained network on the same four inputs).

The probe is the protocol v2 tuned logistic probe unless a row says `mlp:` or `gbm:`. All numbers are test accuracy in percent, as a mean over 5 fleets ± 95 % t interval. Majority-class accuracy is about 35 to 40 %. Full tables are in [tables.md](tables.md), and the raw numbers are in [summary.json](summary.json).

## Results

| features (tuned logistic unless noted) | 64 labels | 256 labels | 1000 labels |
|---|---|---|---|
| anchor | 54.8 ± 8.0 | 71.9 ± 1.5 | 75.5 ± 1.1 |
| anchor + residual bank (label-free HNC) | 44.6 ± 4.3 | 64.9 ± 5.8 | 73.9 ± 1.9 |
| anchor + steered member (few-label HNC) | | 69.8 ± 2.8 | 75.3 ± 1.3 |
| anchor + random walk bank (same step) | 57.0 ± 4.4 | 73.3 ± 1.6 | 75.9 ± 0.8 |
| anchor + drift-matched random bank | 54.4 ± 2.5 | 70.2 ± 1.8 | 73.8 ± 0.8 |
| anchor + 3 independent anchors | 56.7 ± 4.6 | 73.9 ± 1.5 | 76.2 ± 0.8 |
| anchor's four inputs (in4) | 58.4 ± 9.1 | 66.9 ± 1.8 | 68.0 ± 1.8 |
| raw six columns | 88.2 ± 2.4 | 93.1 ± 0.9 | 94.0 ± 0.8 |
| untrained network on raw six | 73.6 ± 4.4 | 91.5 ± 1.0 | 94.7 ± 0.6 |
| anchor + raw six | 81.3 ± 6.7 | 94.0 ± 0.9 | 95.7 ± 0.6 |
| anchor + raw six + TAS/fuel-flow residuals | 82.6 ± 7.1 | 94.2 ± 0.3 | 95.7 ± 0.8 |
| **MLP on raw six (direct classifier)** | **90.1 ± 2.5** | **94.6 ± 0.5** | **96.3 ± 0.7** |
| gradient boosting on raw six | 53.8 ± 2.9 | 75.6 ± 2.4 | 87.3 ± 1.6 |

Paired differences against the anchor (percentage points, mean ± 95 % t):

| | 64 | 256 | 1000 |
|---|---|---|---|
| + residual bank | -10.2 ± 10.3 | -7.0 ± 4.7 | -1.6 ± 1.4 |
| + steered member | | -2.1 ± 2.4 | -0.2 ± 1.5 |
| + random bank | +2.2 ± 5.1 | +1.4 ± 0.2 | +0.4 ± 0.8 |
| + drift-matched random bank | -0.4 ± 6.6 | -1.8 ± 2.6 | -1.7 ± 1.6 |
| + independent anchors | +1.9 ± 7.1 | +2.0 ± 1.1 | +0.7 ± 1.2 |
| + its own inputs (discard gate) | +11.6 ± 9.1 | +4.2 ± 1.8 | +1.5 ± 1.2 |
| + its first layer (discard gate) | +6.4 ± 8.4 | +4.0 ± 1.5 | +1.7 ± 1.3 |
| + untrained net on its inputs (gate control) | +6.2 ± 8.5 | +2.6 ± 0.8 | +1.0 ± 1.2 |

Walk diagnostics (held-out, averaged over fleets and members):

| walk | output MSE / 2 (standardised units) | residual novelty of the final representation | CKA to anchor |
|---|---|---|---|
| random (step 2) | 0.0005 | 0.02 | 0.99 |
| drift-matched random (step 20) | 0.076 | 0.25 | 0.50 |
| residual novelty | 0.096 | 0.85 | 0.02 |
| steered, 1000 labels | 0.069 | 0.42 | 0.53 |
| steered, 256 labels | 0.075 | 0.42 | 0.56 |

## Reading

1. **HNC does not help.** Neither the label-free novelty bank nor the few-label steered member beats the anchor at any budget. The novelty bank hurts most at low labels (-10 points at 64). It finds directions that are almost orthogonal to the anchor (CKA 0.02) and carry no setting information. The steered member ties the anchor at 1000 labels and loses 2 points at 256, the same overfitting pattern as round 4's few-label steering. Independent anchors and a random-walk bank do as well or better than any HNC bank.
2. **The discard gate says there is little to find.** Adding the anchor's own four inputs or its first layer adds +1.5 to +1.7 at 1000 labels. An untrained network on the same inputs adds +1.0. Whatever the anchor discards from its inputs is worth about one point and is recoverable for free. The anchor's inputs also hold little of the setting: about 68 to 77 % accuracy whatever is done with them.
3. **The raw columns win, as expected.** Given TAS together with temperature, altitude and weight, the Mach and its place on the curve are almost determined. A linear probe on raw6 reaches 94 %, and a small MLP reaches 96 % at 1000 labels and 90 % at 64. The oracle (true Mach position rounded to the nearest setting) is about 98.7 %, so the remaining errors are mostly simulator noise. Adding the anchor to raw6 gains +1.7 at 1000 labels and loses 7 points at 64. That gain is matched by an untrained network on raw6 (+0.7) and beaten by the MLP on raw6. The physics residual features (measured minus predicted TAS and fuel flow) add nothing beyond raw6 plus the anchor.
4. **Why this is the expected outcome.** HNC can only move a representation of the anchor's inputs while keeping its TAS and fuel-flow predictions. The setting is mostly carried by the *measured* TAS (relative to what the conditions predict), which the anchor never sees, and that measurement is the one thing the "predict TAS and fuel flow" pretraining treats as a target rather than an input. A label-free walk cannot put it back.
5. **Caveat on drift.** At the K2 solver settings, the steered and novelty walks change held-out outputs by more than the anchor's own test error for TAS (mean squared output change of about 0.14 to 0.19 in standardised units, against an anchor TAS test MSE of about 0.065). So "function-preserving" holds on the steering rows but is loose off them. The low-drift random walk (MSE 0.0005) also gives no gain, so tighter preservation would not change the verdict.

## What would make this setting worth another look

Only a version where the raw columns are genuinely weak would be worth testing. Examples are a setting signature that lives in long time-series context (autothrottle behaviour or speed-schedule dynamics across many minutes) that a per-row classifier cannot see, with an encoder pretrained on sequences. Even then, the PR #22 gate should run first.

## Reproduce

    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.aircraft_cruise build --workers 4    # ~45 min
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.aircraft_cruise probe --workers 4    # ~25 min
    python -m hnc_repr.experiments.aircraft_cruise analyze
    # rerun variants (TAS as an input): add --variants ff5 mask6 to each stage (~1.5 h build, ~25 min probe)

Weights and walk checkpoints go to `runs/aircraft_cruise/` (git-ignored). On 4 CPU cores, the drift-matched random walks were the slow part: on two fleets they ran the full 400 steps.
