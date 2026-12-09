# R6 unified result provenance (2026-12-05)

The existing task-3 run and `unified_config.yaml` share SHA256
`8852a100a22f2653f0b617903daa354114e561403d0e5cb817d5185213b1fa9d`.
The run metadata records 193 subjects. The primary representation table has
193 subjects in every row and `transform=log`. The config specifies
`md_primary: natural_log_before_pooling` and `protocol_in_primary: false`;
protocol sensitivity is a separate analysis label. These are the unified
results and can be used without a preliminary label for F3e, F3f and F4d.

Primary log-MD ΔR² [95% CI]: DK region mean 0.458 [0.354, 0.557], DK region
profile 0.525 [0.409, 0.626], column mean 0.527 [0.442, 0.615], full column
0.560 [0.482, 0.641], PCA-3 0.561 [0.482, 0.643]. Pairwise values and CIs
must be taken from `task3/summary/representations/original_Holm38_comparisons.csv`
or `exploratory_full_PCA3_minus_column_mean.csv`, not obtained by subtracting
the independent metric CIs.

The repository has no source files named F3e, F3f or F4d. The current summary
notebook uses a different panel naming scheme. Its panels have not been
silently relabeled; figure integration requires identifying the target figure
source or caption in that scheme.
