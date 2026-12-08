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
