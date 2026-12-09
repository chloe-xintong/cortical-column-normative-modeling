# S3-6 α-grid sensitivity — results

Record: `PLAN.md` (commit 9c61671). Judgement per PLAN.md section 3.

Reproduction check: original rule re-applied to recomputed kernels matches stored R6 α in all folds; max |prediction difference| 3.1e-12 years.

## (a) Prespecified judgements

- Holm38: 0/38 judgements flip.
- Holm32: 0/32 judgements flip.
- Depth gain and 6-point non-inferiority: 0/8 judgements flip.

(a) met: no.

## (b) ΔR² change > 0.01 with CI excluding 0

- 0 of 54 representation × version × transform rows have |Δ| > 0.01 with a 95% CI excluding 0.

Largest |Δ|: representations primary log R-contrast, +0.0000 [+0.0000, +0.0000].

(b) met: no.

## Judgement: **Not sensitive**

Per PLAN.md section 4: later new analyses use the original estimator; extended results go to the supplement.

Files: `alpha_metrics.csv`, `alpha_selected.csv`, `holm38_both.csv`, `holm32_both.csv`, `depth_series_both.csv`, `spatial_vs_ico4.csv`.
