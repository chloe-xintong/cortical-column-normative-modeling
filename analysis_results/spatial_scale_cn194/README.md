# CN194 spatial-scale rerun

Excludes D0271 and D0285 for source-image structural abnormalities. This replaces the CN196 spatial-scale comparison for manuscript reporting once the new jobs finish and validation passes. Historical CN196 results are retained under `../spatial_scale_unified/`.

All eight scales (DK, Schaefer 100/200/400, ico3/4/5, full fsaverage), both log/raw MD transforms, and primary/thickness-adjusted models are refitted. All 201 ico4 diagnostic runs are repeated too. Fold-local imputation, nuisance regression, standardization, alpha tuning and covariate-only baselines are newly fitted without the two excluded subjects. Only subject-independent source sampling and parcel pooling are reused; the prepared design rows are checked exactly against their CN196 sources, including missing values.

The original 20-repeat outer **and inner** split assignments are retained by subject ID with the two subjects removed from each set. This does not regenerate KFold on a shorter array, which would reassign participants. Numerical tests check all 20 nested partitions and exclusion invariance, and the final summary checks saved split IDs and OOF coverage.

All other settings remain fixed: 21 depths, 29-point alpha grid, pooled inner MSE, participant-paired bootstrap with 10,000 draws, comparisons against ico4, ±0.01 ΔR² equivalence margins, and one fixed Holm family of 32. Two-sided difference tests use centered bootstrap errors; equivalence uses percentile-bootstrap boundary tails (the old implementation algebraically used these same tails despite its centered-null description). Both use plus-one correction. Pointwise 95% and 90% CIs are reported.

Submission IDs are recorded in `outputs/submission.json`. Preparation must complete successfully before the model and diagnostic arrays start; summary depends on both arrays. The completion indicator is `outputs/summary/run_metadata.json` with `status=complete`. The final report is `RESULTS.md`; no CN194 conclusion should be inferred from CN196 outputs while jobs are pending.
