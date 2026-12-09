# Equal-dimension sensitivity — status note (written 2026-12-08)

**No record before running.** This analysis (train-fold PCA to K = 50 components before ridge; all ten representations;
primary and thickness-adjusted versions) has no plan or record written before it was run. The scripts
(`run_equal_dim.py`, `run_equal_dim.sbatch`, `summarize_equal_dim.py`) and the summary results
(`equal_dim_metrics.csv`, `equal_dim_paired.csv`) were committed together, after the run, in d3fc8aa
(2026-12-06 15:22). K = 50, the comparison set and the reference (ico4) were therefore not fixed in advance of seeing
results.

**Status of the results.** Descriptive only. The paired p values in `equal_dim_paired.csv` (two-sided bootstrap, ico4
as reference) are **not corrected** for multiple comparisons (9 comparisons × 2 analyses × 2 versions) and should not be
used for confirmatory claims.

Run: Slurm array 378656 (200 tasks = 10 representations × 20 repeats), 2026-12-06 14:37–15:11, all tasks completed
without errors. Out-of-fold predictions: `oof/<representation>/`; input check: `check/DK_repeat_00.csv` (both committed
2026-12-08 with this note); task logs in `logs/` (not committed).

## Addition 2026-12-08: region mean MD (`reg-mean`), post hoc

**Added after the results above were seen, on request.** `reg-mean` is the DK region profile averaged over depth
(68 values per participant), identical to R6 `R-reg-mean`. Check: with all components retained, predictions equal
R6 `R-reg-mean` (repeat 0, max |difference| 2.6e-12, α identical). Run: Slurm array 379943 (tasks 200–219, 20
repeats; no other task re-run); `oof/reg-mean/`. Summaries regenerated: rows for the other representations are
unchanged (max difference ~1e-15). New pairs: `reg-mean − ico4` and `col-mean − reg-mean`. Descriptive, uncorrected p.

| ΔR² [95% CI] | Primary, original | Primary, K = 50 | Thickness adj., original | Thickness adj., K = 50 |
|---|---|---|---|---|
| Region mean MD | 0.458 [0.354, 0.557] | 0.456 [0.353, 0.557] | 0.211 [0.126, 0.299] | 0.212 [0.124, 0.301] |
| Column mean | 0.527 [0.442, 0.615] | 0.507 [0.427, 0.592] | 0.257 [0.183, 0.340] | 0.252 [0.177, 0.336] |
| Column mean − region mean MD | +0.069 [0.018, 0.127] | +0.051 [0.008, 0.103] | +0.046 [0.005, 0.091] | +0.041 [0.008, 0.080] |
