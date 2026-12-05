# Depth gap check — plan (2026-12-05)

Goal: explain why the same representation (ico4 full column, log MD, primary) gives
ΔR² 0.519 in the 12-02 second-round comparison / point-sampling density figure and 0.560
in R6 / depth series (column mean 0.506 vs 0.527; depth gain 0.013 vs 0.033).

Rules: read existing results only; never modify or overwrite them; all new files go in
`analysis_results/depth_gap_check/`; reruns reuse existing code, subject lists, fold
splits and seeds; stop and report on any mismatch or uncertainty.

## Step 1 — configuration diff (read only)
Sources: `spatial_scale_unified/`, `representation_step1/` (run_metadata.json, configs,
scripts/summarize.py) vs R6 (`validation_pre_nm/R6_PROVENANCE_2026-12-05.md`: scripts,
config, hashes). Output `config_diff.md`, one table comparing:
1. subject count and list (IDs present in only one run)
2. covariates: sex, coverage, protocol, thickness (included? encoding?)
3. MD scale (log or raw)
4. depth range and node set (4687 nodes × 21 depths?)
5. preprocessing order: residualization, standardization, PCA; inside training folds?
6. feature scaling (÷√p or other)
7. α grid: initial range, extension rule, smallest/largest α actually used
8. outer folds, repeats, inner folds, seeds
9. ΔR² formula and baseline model

## Step 2 — α distribution
For both runs, α selected in each outer fold for full column and column mean;
frequency table `alpha_by_run.csv`:
`run, representation, version, alpha, n_folds, is_grid_min, is_grid_max`.

## Step 3 — decomposition reruns
Start from R6; change one item at a time; column mean and full column only; primary only.
- G0 no change (must reproduce 0.527 / 0.560 within 1e-6; stop otherwise)
- G1 add protocol covariate, encoded as in round 2
- G2 round-2 subject list (if different)
- G3 round-2 α grid and extension rule
- G4 G1–G3 together (should approach 0.506 / 0.519; report if > 0.005 off)
- G5… one per other difference found in step 1
Output `decomposition.csv`:
`run, change, delta_r2_colmean, delta_r2_full, gap, gap_ci_low, gap_ci_high`;
gap CI from the subject-bootstrap function in `spatial_scale_unified/scripts/summarize.py`,
same bootstrap count and seed as depth series.

(Step 4 — protocol vs age, descriptive: `protocol_age.csv`.)
