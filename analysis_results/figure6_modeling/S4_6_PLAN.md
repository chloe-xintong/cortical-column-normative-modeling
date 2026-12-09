# S4-6 learning curves — post hoc supplement (2026-12-09)

This is a post hoc addition, defined after the PCA-N and V4-Z results were inspected. Freeze this plan in a separate commit before running the analysis. Existing primary results and model choices remain fixed.

## A. Young PCA basis sample size

- Source: the frozen PCA-N cohort, 37 young CN and 156 older CN; log MD at 21 depths and the same nodes. Use `pca_n.node_mean` and `pca_n.pca_basis` without changing missing-data handling or sign convention.
- Reference bases: all 37 young CN and all 193 CN, each centered by its own node mean and fit using the same PCA procedure. The 193-CN basis is descriptive only.
- For n = 5, 10, 15, 20, 25, 30, draw 200 subsets without replacement from the 37 young CN, independently for each n, using NumPy `default_rng(20261209)` in ascending n and repeat order. Refit node means and the PCA basis on each subset.
- For PC1–3, compare corresponding unit loading vectors by absolute cosine similarity (sign invariant; no permutation or Procrustes alignment). Report median and 5th percentile across the 200 repeats against each reference, plus individual repeat values. Record the reference-to-reference similarity and explained variance. A component swap is counted as instability.

## B. Z2 normative model training size

- Source and evaluation: the same 193-CN PCA-N cohort, all-37-young basis, fixed 5-fold V4-Z assignment (`v4z.folds`, seed 196), and the 156 older-CN held-out participants. For each fold, the training pool is **all young and older CN outside that fold**, as in the original Z2 OOF analysis. Downsample the training pool to 25%, 50%, 75%, and 100%; thus the x axis is the actual total training n (young plus older). Draw proportionally within the four frozen age bands, using a deterministic largest-remainder allocation, and sample without replacement. Repeat 50 times at each fraction using `default_rng(20261209)`; the 100% subset is identical across repeats and may be fit once while retaining 50 replicate records.
- Freeze the PCA basis, Z2 design, 193-CN spline knots, predictive t distribution, and 5-mm spatial kernel. Fit `v4z.fit_candidate` with heteroscedasticity and raw PCA score scale. Compare pooled 5-mm weights with identity weights (no spatial pooling), using the same train/test draws. Do not retune model settings.
- Score held-out older CN only. For each fraction, repeat, and pooling setting, aggregate the five held-out folds at participant × valid-node × PC values. Report ±2 coverage, upper and lower tail fractions, and mean log predictive density (raw PCA score units) for all older CN and the 70–78 age group. Also report the median fitted node × PC variance-age slope γ across the five folds. Keep per-fold training counts and metrics, and summaries across repeats (median and 5th/95th percentiles). Use identical finite-value masks for paired pooling comparisons; report denominators.
- Coverage acceptance interval is 93.5%–97%. This is a descriptive learning curve; no new model selection or confirmatory claim follows from it.

## Runtime gate and deliverables

- After this plan commit, benchmark one representative Z2 fit with pooling and one with identity weights. Estimate total wall time for 5 folds × (3 fractions × 50 repeats + one 100% fit) × 2 settings, plus PCA and plotting, allowing for measured data-loading time. If the estimate exceeds 2 hours, report it and await a decision on repeats before launching the full run.
- Save a reproducible script, raw repeat metrics, summary CSV, run metadata (seed, source commit, counts, elapsed time), and one two-panel supplement figure (PNG and PDF). Panel A: n versus absolute cosine, PC1–3, median and 5th percentile for each reference. Panel B: actual training n versus coverage and mean log predictive density, pooled and unpooled curves; show the 93.5%–97% band in the coverage view. Include all-older and 70–78 results without obscuring either.
