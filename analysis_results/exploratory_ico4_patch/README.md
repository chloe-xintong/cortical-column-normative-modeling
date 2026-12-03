# SS-E1 ico4 patch-mean (exploratory)

- `features/`: patch assignment, `X_ico4_patchmean_log.npy`, NaN fractions, patch summary.
- `models/oof_repeat_XX.csv`: Ridge OOF (SSU settings, 196, 20 repeats).
- `metrics.csv`: ΔR² (vs intercept baseline) per representation, patch and SSU references.
- `paired_comparisons.csv`: patch − reference ΔR² difference, 95% percentile CI, one-sided p = P(diff ≤ 0),
  MDE = 2.49 × bootstrap SE; 10,000 subject draws, seed 20261202. Descriptive, no Holm.
  Only `matched_representation=True` rows (patch_full vs full profiles) are like-for-like; SSU saved no
  ico4 point-sampled col-mean / PCA-3 OOF, so item 1 for those is not available.
