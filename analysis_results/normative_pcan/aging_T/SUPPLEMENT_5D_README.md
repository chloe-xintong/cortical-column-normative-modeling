# 5D DK regional supplementary table

The presentation-ready supplement is `TableS_A8_DK68.csv` (also exported as `.xlsx`) and `FigS_A8_DK_forest.pdf`/`.png`. Its V2 fraction uses the bilateral DK region depth-contrast R9 model A slope, as specified in `FigS_A8_DK_forest.caption.md`. Regenerate with `python analysis_results/normative_pcan/aging_T/build_5d_forest.py`.

The older 204-row `supplement_5d_dk68_pc123.csv` is a separate long-format node-map ratio and **does not provide the right-hand forest column**. Use the 68-row table for the requested 5D supplement.

`supplement_5d_dk68_pc123.csv` contains 204 rows (68 DK regions × PC1–PC3). The A8 columns are the 55→75-year Δ in young-reference SD units, percentile bootstrap 95% CI (2,000 draws), and BH-FDR q across all 204 region–PC tests, copied from `a8_dk68_inference.csv`. PC2 positive means higher MD in outer than inner cortex.

The V2 columns are **post-hoc descriptive** values from the primary V2 condition (version A, effective FWHM 2.12 mm, ventricle-median CSF diffusivity, blur on MD). For each region and PC, `v2_obs_delta_T_equivalent` and `v2_sim_delta_T_equivalent` are means of the paired finite node values in `outputs/v2_simulation/posthoc/b_node_maps.csv`; `v2_simulated_fraction` is simulated mean divided by observed mean. The simulated map uses the observed young reference, so numerator and denominator have matched units. V2 uses its 4,517-node mask, whereas A8 inference uses 4,687 nodes. Thus the displayed A8 Δ must not be used as the fraction's denominator. Fractions are signed, can exceed 1, and become unstable when the V2 observed mean is near zero; they are not causal attributable fractions or inferential estimates.

The fraction and its two component means are blank when a region has no paired finite V2 nodes; the fraction alone is blank when its observed V2 mean is zero. `v2_fraction_missing_reason` states why. In this run all 204 fractions are available, so there are no blank cells.

No inter-region pairwise comparisons were run. Yeo 7 network and Mesulam hierarchy summary tests are deferred until the A10 atlas choice is fixed.

Regenerate with `python analysis_results/normative_pcan/aging_T/build_5d_supplement.py` from the repository root.

## S–A axis / thickness comparison (post hoc)
`FigS_5D_SA_axis.pdf`/`.png`: DK-level scatter of A8 PC1 Δ and the R9 model A slope (PC2/PC3 for reference) against the
Sydnor 2021 S–A axis and the sample thickness Δ 55→75 y (full-age linear slope kept as sensitivity in the CSV), with node- and DK-level spin-test Spearman ρ. Record, results and
caption: `SA_AXIS_COMPARISON_2026-12-06.md`. Regenerate with `run_sa_axis.py` then `build_5d_sa_axis.py` (repo root).

## Node maps of the 5C Δ (post hoc display)
`FigS_A8_5C_node_maps.pdf`/`.png` (per-PC scales) and `FigS_A8_5C_node_maps_common_0p6.pdf`/`.png` (±0.6 for all
PCs). Caption: `FigS_A8_5C_node_maps.caption.md`; checks: `5C_NEGATIVE_VALUE_AUDIT.md`. Regenerate with
`build_5c_maps.py` (needs nilearn).

## Regional age scale of PC1 (post hoc)
`FigS_age_scale_heatmap_lobe`, `FigS_age_scale_heatmap_peak`, `FigS_age_scale_trajectories` (`.pdf`/`.png`); tables
in `age_scale/`. Record, results and captions: `AGE_SCALE_2026-12-06.md`. Regenerate with the `age_scale_bootstrap`
sbatch array, then `python -m analysis_results.normative_pcan.aging_T.build_age_scale`. The peak-age-sorted heatmap
is not informative (all regions peak at 78 y under the df = 2 spline).
