# E3: Mixed-type benchmark datasets and frozen split manifests

## Question

Does the default HNC tabular pilot run end to end on real mixed-type tables (numeric plus categorical columns, classification and regression), and are its results reproducible from a frozen split manifest?

This is infrastructure. The numbers below are a smoke benchmark, not a test of H1 to H3: the probes use a fixed regularisation (C = 1 for logistic, alpha = 1 for ridge) and full probe labels.

## Setup

**Datasets.** Eight tables, each loaded through `data/manifests/<name>.json`. Every manifest pins the source (a raw GitHub URL at a 40-character commit, or a scikit-learn bundled loader), the sha256 of the source bytes (or of the canonical float64 arrays for scikit-learn data), the schema, the target, excluded columns, the licence, an optional row subsample, the sha256 of the encoded target, and split permutations for seeds 0 to 4 with their own sha256. Loading checks every checksum and fails loudly on a mismatch.

| dataset | task | rows used (source) | numeric | categorical | source | licence |
|---|---|---|---|---|---|---|
| wine | classification, 3 classes | 178 | 13 | 0 | `sklearn.datasets.load_wine` | scikit-learn BSD-3; UCI data CC BY 4.0 |
| digits | classification, 10 classes | 1,797 | 64 | 0 | `sklearn.datasets.load_digits` | scikit-learn BSD-3; UCI data CC BY 4.0 |
| diabetes | regression | 442 | 10 | 0 | `sklearn.datasets.load_diabetes` | scikit-learn BSD-3 |
| adult | classification, 2 classes | 6,000 (48,842) | 5 | 8 | jbrownlee/Datasets@d20fcb6 `adult-all.csv` | UCI CC BY 4.0 (mirror has no licence file) |
| penguins | classification, 3 classes | 344 | 5 | 2 | allisonhorst/palmerpenguins@8957207 | CC0 1.0 |
| abalone | regression (rings) | 4,177 | 7 | 1 | jbrownlee/Datasets@d20fcb6 `abalone.csv` | UCI CC BY 4.0 (mirror has no licence file) |
| california-housing | regression (log value) | 6,000 (20,640) | 8 | 1 | ageron/handson-ml2@7b7e23e | StatLib data; repo Apache-2.0 |
| diamonds | regression (log price) | 6,000 (53,940) | 6 | 3 | mwaskom/seaborn-data@71e2436 | ggplot2 data (MIT); mirror has no licence file |

Four tables have categorical columns and four are regression tasks, so the brief's minimum (6 datasets, 2 categorical, 2 regression) is met. Adult drops `fnlwgt` (a census sampling weight). The three large tables are subsampled to 6,000 rows with a fixed generator; the chosen row ids are stored in the manifest. Bank Marketing and a Covertype subset were left out because no GitHub mirror with a clear licence turned up quickly; adding one is a new spec entry in `hnc_repr/datasets.py` plus `python -m hnc_repr.datasets build <name>`.

**Encoding.** `hnc_repr.datasets.encode` fits everything on the pretraining (SSL) partition only. Numeric columns go through the existing `tabular.preprocess` (median imputation, standardisation, missing indicators). Each categorical column becomes one-hot columns for categories seen in the pretraining rows; a missing value is its own category, and an unseen category maps to all zeros. Integer codes (0 = unseen) and cardinalities are also returned for future embedding encoders.

**Splits.** The manifests store the permutation produced by `tabular.split_indices(n, seed)` for seeds 0 to 4, so splits no longer depend on the NumPy version. Partitions are 40% pretrain, 20% steer, 10% source holdout, 15% probe train, 15% probe test.

**Pilot.** `hnc_repr/experiments/run_benchmark.py` rebuilds the pipeline of `tabular.main` from its parts with the default settings: 2 members, 10 continuation steps, objectives residual and cka, width 64, embedding 16, 300 pretraining steps, 256 steering rows, damping 1e-3, step size 0.1, tolerance 1e-4. Classification uses `probes.probe` (accuracy). Regression uses a new `ridge_probe` with the same block normalisation (test R²). The independent ensemble is the anchor plus 2 encoders pretrained from other seeds. Seeds 0 to 4 (the brief asked for 3; 5 were cheap). Total compute for all 80 runs was about 3 minutes on 4 CPU cores.

## Results

Means over 5 seeds. Differences are paired by seed, with 95% t-intervals (mean ± half-width). Metric is accuracy for classification and test R² for regression. Drift is the largest held-out teacher MSE among the HNC members in each run. "HNC s" and "indep. s" are wall-clock seconds for continuation and for independent pretraining of the extra members.

| dataset | task (metric) | cols in | objective | seeds | raw | anchor | HNC ens. | indep. ens. | HNC − anchor | HNC − indep. | held-out drift (max MSE) | accepted steps | HNC s | indep. s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abalone | regression (r2) | 10 | cka | 5 | 0.513 | 0.449 | 0.471 | 0.472 | +0.022 ± 0.009 | -0.001 ± 0.007 | 3.9e-04 (max 1.0e-03) | 100/100 | 1.0 | 0.8 |
| abalone | regression (r2) | 10 | residual | 5 | 0.513 | 0.449 | 0.479 | 0.472 | +0.030 ± 0.008 | +0.007 ± 0.007 | 2.7e-04 (max 5.0e-04) | 98/100 | 1.3 | 0.7 |
| adult | classification (accuracy) | 99 | cka | 5 | 0.831 | 0.829 | 0.832 | 0.840 | +0.003 ± 0.003 | -0.008 ± 0.006 | 1.2e-04 (max 1.7e-04) | 100/100 | 2.1 | 1.6 |
| adult | classification (accuracy) | 99 | residual | 5 | 0.831 | 0.829 | 0.833 | 0.840 | +0.004 ± 0.006 | -0.007 ± 0.009 | 1.9e-04 (max 2.0e-04) | 92/100 | 2.5 | 1.2 |
| california-housing | regression (r2) | 14 | cka | 5 | 0.665 | 0.630 | 0.638 | 0.659 | +0.007 ± 0.002 | -0.021 ± 0.012 | 2.3e-04 (max 3.2e-04) | 100/100 | 1.0 | 0.8 |
| california-housing | regression (r2) | 14 | residual | 5 | 0.665 | 0.630 | 0.642 | 0.659 | +0.012 ± 0.002 | -0.016 ± 0.012 | 2.3e-04 (max 3.0e-04) | 98/100 | 2.1 | 0.8 |
| diabetes | regression (r2) | 10 | cka | 5 | 0.368 | 0.346 | 0.330 | 0.327 | -0.017 ± 0.013 | +0.003 ± 0.026 | 3.1e-04 (max 4.4e-04) | 100/100 | 0.8 | 0.8 |
| diabetes | regression (r2) | 10 | residual | 5 | 0.368 | 0.346 | 0.324 | 0.327 | -0.022 ± 0.023 | -0.002 ± 0.018 | 2.3e-04 (max 3.3e-04) | 100/100 | 1.3 | 0.8 |
| diamonds | regression (r2) | 26 | cka | 5 | 0.815 | 0.902 | 0.911 | 0.931 | +0.010 ± 0.007 | -0.019 ± 0.020 | 1.4e-04 (max 1.8e-04) | 100/100 | 1.0 | 0.8 |
| diamonds | regression (r2) | 26 | residual | 5 | 0.815 | 0.902 | 0.911 | 0.931 | +0.010 ± 0.005 | -0.019 ± 0.016 | 2.2e-04 (max 2.6e-04) | 89/100 | 2.0 | 0.8 |
| digits | classification (accuracy) | 64 | cka | 5 | 0.902 | 0.859 | 0.873 | 0.881 | +0.014 ± 0.017 | -0.008 ± 0.014 | 1.8e-04 (max 2.1e-04) | 100/100 | 1.4 | 1.2 |
| digits | classification (accuracy) | 64 | residual | 5 | 0.902 | 0.859 | 0.873 | 0.881 | +0.014 ± 0.014 | -0.008 ± 0.014 | 1.9e-04 (max 2.1e-04) | 44/100 | 5.2 | 1.1 |
| penguins | classification (accuracy) | 11 | cka | 5 | 0.988 | 0.981 | 0.992 | 0.988 | +0.012 ± 0.021 | +0.004 ± 0.011 | 1.7e-04 (max 2.3e-04) | 100/100 | 0.9 | 1.0 |
| penguins | classification (accuracy) | 11 | residual | 5 | 0.988 | 0.981 | 0.992 | 0.988 | +0.012 ± 0.021 | +0.004 ± 0.011 | 2.3e-04 (max 2.6e-04) | 100/100 | 1.3 | 1.0 |
| wine | classification (accuracy) | 13 | cka | 5 | 0.933 | 0.948 | 0.956 | 0.956 | +0.007 ± 0.021 | +0.000 ± 0.000 | 5.2e-04 (max 7.5e-04) | 100/100 | 0.7 | 0.7 |
| wine | classification (accuracy) | 13 | residual | 5 | 0.933 | 0.948 | 0.956 | 0.956 | +0.007 ± 0.021 | +0.000 ± 0.000 | 3.6e-04 (max 3.9e-04) | 95/100 | 1.3 | 0.8 |

Dimension-matched results (PCA of the ensemble to 16 dimensions) and per-member metrics are in `summary.json` and `runs/*.json`.

**Reproducibility.** Three stored runs (adult residual seed 0, diamonds cka seed 2, penguins residual seed 4) were re-run from their manifests and matched exactly on scores, member metrics and step logs. `tests/test_datasets.py::test_pilot_reproducible_from_manifest` checks the same on a small configuration.

## Verdict

The infrastructure claim holds. The pilot runs end to end on all 8 tables, including the 4 with categorical columns and the 4 regression tasks, with held-out teacher drift at about 1e-4 to 5e-4 MSE (the same order as the breast-cancer baseline) and identical results when re-run from a manifest.

Signals worth following up, not claims:

- HNC beats the anchor with intervals that exclude zero on abalone (both objectives), california-housing (both) and diamonds (both). Diabetes goes the other way (−0.02 R², interval touching zero for residual).
- HNC does not beat the independent ensemble anywhere with an interval that excludes zero, and is clearly behind it on california-housing (about −0.02 R²). This matches the open question in H1.
- On 6 of 8 datasets the raw linear probe beats the anchor (for example digits 0.902 vs 0.859, california-housing 0.665 vs 0.630). The 300-step VIME-style anchor is weak on these tables, so gains over the anchor should be read with that in mind; E1 should report raw as a baseline too.
- With residual steering on digits only 44 of 100 continuation steps were accepted, against 100 of 100 for cka. It is the widest table without categoricals (64 columns) and worth a look in E4.

## Caveats

- Fixed probe regularisation and full probe labels; no tuning. Small test splits on wine (27 rows), penguins (52) and diabetes (67) make their differences noisy; wine's HNC and independent ensembles tie on every seed.
- One-hot columns are corrupted cell by cell, as in the existing VIME-style `corrupt`, so a corrupted row can have zero or two active categories in a group. A group-aware corruption would be more faithful for categorical data.
- The two objectives share a first random step and the generator, so cka and residual results are correlated within a seed.
- Subsampling to 6,000 rows keeps runs fast but is not the full table.
- Mirrors of UCI data on GitHub do not carry their own licence; the manifests record the original data licence.

## Notes for the README (for a later merge)

- `data/` is in `.gitignore`, so the manifests were committed with `git add -f`; `runs/` is ignored too, so `results/e3_benchmark/runs/*.json` were force-added as well. Adding `!data/manifests/` (after un-ignoring `data/`) or moving the cache rule to `data/cache/` would make later edits less surprising. (Resolved on `main`: `.gitignore` now ignores `/data/*` except `data/manifests/`, and `/runs/` only at the top level.) Source files are cached in `~/.cache/hnc-repr` (override with `HNC_DATA_CACHE`).
- Commands: `python -m hnc_repr.datasets verify`, `python -m hnc_repr.datasets list`, `python -m hnc_repr.experiments.run_benchmark --seeds 0 1 2 3 4 --jobs 4`, and `--summarise` to rebuild the table.
- `hnc_repr/experiments/` has no `__init__.py` in this branch (E1 adds one); it imports fine as a namespace package. (Resolved on `main`: the package now has an `__init__.py`.)
- Collected into the README, "Datasets and split manifests" and "Running the experiments".

## Files

- `hnc_repr/datasets.py`: specs, manifest builder, checksum-verified loader, split access, train-only encoding.
- `data/manifests/*.json`: 8 manifests.
- `hnc_repr/experiments/run_benchmark.py`: pilot driver, `ridge_probe`, summary and reproducibility check.
- `tests/test_datasets.py`: 11 tests (12 cases).
- `results/e3_benchmark/runs/*.json` (80 runs), `results/e3_benchmark/summary.json`.

Environment: Python 3.13, torch 2.15.0 (CPU), scikit-learn 1.10.0, NumPy 2.5.3, SciPy 1.18.1.
