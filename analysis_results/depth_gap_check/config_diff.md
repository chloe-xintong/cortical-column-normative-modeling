# Config diff: round 2 (12-02 representation comparison / point-sampling density figure) vs R6 (depth series)

Sources
- Round 2: `representation_step1/config_expanded.json`, `scripts/run_analysis.py` (run_repeat, kernels, transform, ridge_predictions), `outputs/inputs/cohort.csv`, `outputs/summary_expanded/`; the ico4 point in the density figure is `spatial_scale_unified/` (`config.json`, same settings and same numbers: col-full 0.519428 [0.431510, 0.610663] in both).
- R6: `validation_pre_nm/unified_config.yaml` (SHA256 8852a100…), `task3/scripts/pre_common.py`, `run_models.py`, `summary/representations/`.

| # | Item | Round 2 | R6 | Different? |
|---|---|---|---|---|
| 1 | Subjects | 196 (Figure 5 frozen CN196) | 193 | **Yes**: only in round 2: D0271, D0285 (source-image exclusions in R6), D0343 (sex pending). None only in R6. |
| 2a | Sex | `SUBJECT_SEX − 1` | `sex_binary` from validated demographics (codes 1/2 only) | **Yes, for D0343 only**: round-2 sex code is 9 → covariate value **8**. The other 193 subjects are coded identically (0 mismatches). |
| 2b | Coverage | coverage_fraction, unpenalized | same | No (identical values) |
| 2c | Protocol | **P2 vs P1/P3/P4 (0/1), unpenalized, in primary** | not in primary (`protocol_in_primary: false`; separate sensitivity with P2/P4 dummies) | **Yes** |
| 2d | Thickness | sensitivity only (global mean thickness) | same | No |
| 3 | MD scale | log before pooling | log before pooling | No |
| 4 | Nodes × depths | 4687 × 21 (`column_log_profiles.npy`) | 4687 × 21 (`spatial_scale_unified/outputs/inputs/ico4_log.npy`) | No: values identical to 1.8e-15, identical NaN pattern, same row order |
| 5 | Preprocessing | train-only mean imputation → covariate residualization → standardization (→ PCA); column mean = nanmean of log MD over depths | same functions (R6 imports `transform`, `ridge_predictions` from round-2 `run_analysis.py`) | No |
| 6 | Feature scaling | training population SD (<1e-12 → 1); no √p scaling | same | No |
| 7 | α grid | fixed `logspace(-6, 8, 29)`; no expansion | `logspace(-3, 3, 13)`, extend one decade (0.5 spacing) at a selected endpoint, ≤2 rounds → effective range 1e-5 … 1e5 | **Yes** |
| 7b | α actually used (primary) | col-full: 1e-6 in 97/100 folds; col-mean: 1e-6 in 74/100, else 3.2–1000 | col-full: 1e-5 in 100/100; col-mean: 1e-5 in 98/100, 316 in 2/100 | (see `alpha_by_run.csv`) |
| 8a | Outer splitter | **unstratified `KFold(5, shuffle, 20261202+repeat)`** | **age-stratified `StratifiedKFold`** (age quantile bins, 5 → fewer if needed) | **Yes** |
| 8b | Inner splitter | unstratified KFold, seed 20261202+101·repeat+fold+1 | stratified, same seed formula | **Yes** (splitter) |
| 8c | Repeats / folds / seeds | 20 / 5 outer / 5 inner, seeds as above | same | No |
| 8d | Inner selection | pooled inner-validation MSE | same | No |
| 9 | ΔR² | mean(baseline SE − model SE) / population age variance; baseline = unpenalized OLS on the same covariates; subject losses averaged over repeats | same | No (baseline differs only through the covariate set) |

Summary of differences: (1) subject list 196 vs 193, (2a) D0343 sex coded 8, (2c) protocol covariate, (7) α grid / expansion rule, (8a/b) stratified vs unstratified splits.
Note the subject list and splitter are not separable from the folds: changing N changes every split.
