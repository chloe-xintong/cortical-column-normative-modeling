# S3-6 α-grid sensitivity (post hoc; record written and committed before any run; 2026-12-08)

Post hoc. Written after the R6 results were seen, including the selected-α distributions (e.g. `depth_gap_check/alpha_by_run.csv`:
R6 col-full selected the lowest reachable α, 1e-5, in 100/100 primary folds). Original R6 outputs are not modified.

## 1. Estimators

- **Original**: R6 `select_alpha` (`validation_pre_nm/task3/scripts/pre_common.py`): initial grid 10^-3 … 10^3, 13 points
  (spacing 0.5 log10), at most 2 expansions of one decade at the selected endpoint (reachable range 1e-5 … 1e5).
  Results are taken from the existing R6 outputs (`validation_pre_nm/task3/{representations,spatial,patch}`,
  `depth_series/oof_six_depths`); not refitted.
- **Extended**: same initial grid, same expansion logic (one decade at the selected endpoint, spacing 0.5 log10, pooled
  inner-validation MSE), no limit on the number of expansions; fixed bounds 1e-12 (lower) and 1e6 (upper). Expansion
  continues while the optimum is at an endpoint, until an interior optimum or the bound is reached (an optimum at a bound
  is accepted and flagged). Recorded per representation and outer fold: selected α, number of expansions, whether it is at
  the old reachable boundary (1e-5 / 1e5) and at the new bound (1e-12 / 1e6).
- **pinv** (reference, descriptive only, not used in any judgement): minimum-norm solution, α → 0 limit.

All three in dual form (n × n Gram matrix, eigendecomposition of the training kernel, R6 `ridge_predictions`). Because
α down to 1e-12 is below the numerical noise of the clipped eigenvalues of rank-deficient kernels, the extended and pinv
fits treat eigencomponents with eigenvalue ≤ λ_max · n · machine-ε as exactly zero (their exact contribution to test
predictions is zero, since K_test,train v = 0 for v in the null space of K_train,train; this is the standard pinv cutoff).
Check before use: the same cutoff applied at the original selected α reproduces the stored R6 OOF predictions
(tolerance 1e-5 years, as `summarize.py`); otherwise stop and report.

Unchanged from R6: cohort (193 CN), outer 5 folds × 20 repeats and inner 5 folds (age-stratified, R6 seeds), covariates
(intercept, sex, coverage; + global mean thickness in the thickness-adjusted version), train-only imputation,
covariate residualization and z-scoring (`transform` / `streaming_kernel`), log/raw MD inputs, PCA variance gate,
bootstrap (subject losses averaged over 20 repeats; 10,000 subject draws, seed 20261202).

Reproduction check of the original estimator: kernels are recomputed with the R6 code and the original α rule is
re-applied; selected α and OOF predictions must match the stored R6 outputs (α exactly, predictions within 1e-5 years);
otherwise stop and report. The original results reported are the stored ones.

## 2. Scope (primary and thickness-adjusted versions; protocol sensitivity not included)

- R6 representations stage (all 11 representations, needed for Holm38): R-reg-mean, R-reg-prof, R-col-mean,
  R-col-full, R-col-pca-1…4, R-col-pca-full, R-contrast; plus the depth-series R-col-pts-6 (depths 0, 4, 8, 12, 16, 20).
  This covers the depth series (column mean, PCA-3, 6 points, 21 points) and the 2×2 (regional mean, regional profile,
  column mean, column profile).
- Spatial: DK, Schaefer100/200/400, ico3, ico4, ico5, fsaverage, log and raw (raw is needed for Holm32); patch (log).

## 3. Sensitivity criteria ("sensitive" if any holds)

(a) A prespecified judgement flips between original and extended:
   - Holm38 (`original_Holm38_comparisons.csv`): `criterion_passed` of any of the 38 rows (includes PCA-1…4 vs 21-point
     non-inferiority);
   - Holm32 (`original_Holm32_comparisons.csv`): `criterion_passed` of any of the 32 rows;
   - depth gain (`exploratory_full_PCA3_minus_column_mean.csv`, main cohort, both versions): R-col-full − R-col-mean and
     R-col-pca-3 − R-col-mean; judgement = 95% CI excludes 0, with its sign;
   - 6 points vs 21 points non-inferiority (as `compute_column_paired_r6.py`, margin −0.01): judgement =
     p_noninferiority < 0.05.
   The extended families are computed with the same code (`summarize.py::comparison`, `representation_family`, the Holm32
   block) on the extended OOF predictions.
(b) For any representation × version × transform: |ΔR²_extended − ΔR²_original| > 0.01 and the paired bootstrap 95% CI
   of that difference (same draws for both) excludes 0.

## 4. Use of the judgement (binding for later analyses)

- **Not sensitive**: all later new analyses (baseline-method comparison, depth-series additions, etc.) use the original
  estimator; extended-estimator results go to the supplement.
- **Sensitive**: prespecified conclusions remain based on the original estimator; extended results are reported
  alongside, labelled as post hoc sensitivity. Later new analyses use the extended estimator as the main estimator; any
  existing representation placed in the same table as them (column profile, regional mean, vol2surf profile, etc.) is
  recomputed with the extended estimator, so that one table uses one estimator.

## 5. Outputs (`analysis_results/alpha_grid_sensitivity/`)

- `oof/<stage>/<transform>/<label>/repeat_XX.csv`: extended and pinv OOF predictions, selected α, expansions, boundary flags.
- `alpha_metrics.csv`: per representation × version × transform: ΔR² (95% CI) under original, extended, pinv;
  extended − original difference and paired 95% CI; α distribution (fraction of folds at the old boundary and at the new bound).
- `alpha_selected.csv`: selected-α frequency table per estimator.
- `holm38_both.csv`, `holm32_both.csv`, `depth_series_both.csv`: side by side under both estimators, with flip flags.
- `spatial_vs_ico4.csv`: ico5, fsaverage, DK, Schaefer100/200/400 (and patch) minus ico4 under both estimators.
- `RESULTS.md`: criterion-by-criterion judgement per section 3; no further interpretation.
