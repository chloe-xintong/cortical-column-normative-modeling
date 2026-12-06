# O3 versus O2-FS sampling geometry: results (amendment d)

Twenty CN subjects (`subjects_20.csv`; 5 young, 15 older). Each method is evaluated at its own native sampling points in subject T1 space, with no node pairing:

- **O2-FS**: native-surface `mri_vol2surf` samples of scanner-RAS coordinate volumes (no `--trgsubject`) at every subject cortex vertex, 4,850,796 columns in total.
- **O3**: actual column points of all valid fsaverage columns, 5,976,485 columns in total.

**Validation.** Native-surface coordinate-volume validation passed: 99.9975% of points (gate 99.9%).

**Invalid O2-FS points.** Points where `mri_vol2surf` returned 0 because they fell outside the DWI field of view are invalid. There are 1,459 such cortex vertices and 15,620 points, mostly in D0218 and D0321; per-subject counts are in `geometry_qc_by_subject.csv`.

**Gate-exceedance points.** The 247 points from the two validation subjects are kept and counted in the `n_flagged` columns.

**Coordinate checks.** At O2-FS projfrac 0, points lie within 2.1e-5 mm of the white vertices (99.9th percentile). O3 column endpoints equal the stored endpoints exactly.

**Curvature bins.** Curvature is the subject's own `?h.curv`; for O3 it is interpolated with the column-construction barycentric weights. Thresholds are set per subject-hemisphere from the native cortex vertices and applied to both methods.

Bin names follow the FreeSurfer convention: positive curvature is sulcal (`sulcal_pos_*`) and negative is gyral (`gyral_neg_*`). The earlier diagnostic `reconstruction_curvature_bins.csv` labelled curv ≥ 0 as "convex", which is the reverse of this convention. The point counts per bin for each method are in `curvature_bin_counts.csv` and `curvature_bin_counts_by_subject.csv`.

## Step 3: Endpoint error (`endpoint_error.csv`)

Pial distances are exact. Every point whose 16-nearest-vertex approximation was nonzero was recomputed with a complete centroid-bound search over all triangles. O3 points with a nonzero result, and the O2-FS top 20, were also checked by literal brute force over every triangle.

| | pial median | p95 | p99 | max |
|---|---|---|---|---|
| O2-FS | 0.10 mm | 0.82 mm | 1.40 mm | 7.30 mm |
| O3 | 0 | 0 | 0 | 0 |

White-end distances are about 0 for both methods. The O2-FS pial median rises with sulcal curvature, from 0.06 mm in the lowest sulcal bins to 0.41 mm in the top 1%.

**Top 20 O2-FS pial errors (4.7–7.3 mm; `pial_endpoint_top20_o2fs.csv`).**

- **Location.** All 20 are in the insula (12) or orbitofrontal cortex (8), with low |curvature| (19 of 20 < 0.13).
- **Which bank.** In every case the closest pial point lies on the **same** bank as the source vertex: it is reached along the pial surface within 3× the straight-line distance + 5 mm. There is no evidence of the projection crossing a sulcus, so no illustration was made.
- **Mechanism.** At these vertices the white-surface normal deviates 59–121° from the white→pial vertex vector (typically 80–120°). Projecting by thickness along the normal therefore lands beside or beneath the cortex: 18 of the 20 points fall in WM on the ribbon (label 2/41) and 2 in GM.

## Step 4: Ribbon containment (`ribbon_containment.csv`)

Fraction of points in same-hemisphere cortical GM:

| depth | O2-FS | O3 |
|---|---|---|
| 0.05 | 0.738 | 0.689 |
| 0.50 | 0.996 | 0.997 |
| 0.95 | 0.664 | 0.667 |

**Caveat.** Containment near the ribbon boundaries (outer and inner depths) is dominated by the 1 mm voxel discretisation of the `ribbon.mgz` labels. It is not used as an accuracy measure. The nearest-neighbour label of a point a fraction of a millimetre from the surface is determined by voxelisation rather than by sampling accuracy.

## Step 5: Blurred tissue purity (`blurred_purity.csv`)

Values at FWHM 2.12 mm, as medians. Band values are the per-point mean over band depths.

| | GM purity, outer 20–35% | GM purity, inner 65–80% | CSF mixing, outer | CSF mixing, inner |
|---|---|---|---|---|
| O2-FS | 0.759 | 0.704 | 0.176 | 0.028 |
| O3 | 0.757 | 0.722 | 0.195 | 0.028 |

The pattern at 1.69 mm is the same. The main between-method differences are in the top-curvature bins.

## Step 6: Template-mapping smoothness, white noise (`noise_smoothness.csv`, `noise_nearest_neighbor_by_subject.csv`)

**Set-up.**
- Each subject has one fixed-seed N(0,1) volume on the MD grid, `default_rng([20261206, subject number])`.
- Depth 0.5. O2-FS uses the complete workflow, `mri_vol2surf --trgsubject fsaverage`. O3 uses trilinear sampling of the stored column point.
- Correlations are within-subject Pearson correlations over pairs of retained ico4 nodes (4,687), in 2 mm geodesic bins on fsaverage white. They are averaged over the two hemispheres, then summarised over the 20 subjects.

**ico4 scale.** At the nearest-neighbour distance (median 4.23 mm), r is −0.002 for O2-FS (subject range −0.024 to 0.030) and 0.007 for O3 (range −0.018 to 0.056). In every distance bin up to 40 mm, |r| < 0.01 for both methods. Any extra smoothing from template mapping is not detectable at ico4 spacing.

**Full-resolution fsaverage (supplementary, beyond the PLAN; `noise_adjacent_vertex_by_subject.csv`).**
- Adjacent retained vertices (median edge 0.70 mm): r = 0.389 for O2-FS (0.353–0.405) and 0.414 for O3 (0.358–0.441). O2-FS is lower than O3 in 20 of 20 subjects.
- Vertex SD: 0.538 for O2-FS and 0.545 for O3, about 1.3% lower for O2-FS. This is consistent with only slight averaging.

**Conclusion (corrected).** Step 6 does **not** support the hypothesis that template mapping adds extra smoothing. The two methods have comparable spatial smoothness. At ico4 spacing both are uncorrelated; at the finest scale O2-FS is, if anything, slightly *less* correlated than O3. The only trace of averaging is a vertex-SD reduction of about 1.3%.

**Template-mapping method (confirmed).** FreeSurfer 7.4.1 (`build-stamp`: 7.4.1-20230614-7eb8460) `mri_vol2surf --trgsubject fsaverage` maps native-surface values to the template with `surf2surf_nnfr`. That function performs a nearest-neighbour forward loop (each target vertex takes its nearest source vertex on `sphere.reg`), then a reverse loop (each source vertex not yet used is added to its nearest target vertex), and finally divides by the number of hits. This is confirmed by every one of the 40 step-6 run logs (`noise/<subject>/o2fs_<hemi>.log`: "surf2surf_nnfr", "Forward Loop", "Reverse Loop", "Dividing by number of hits"). Across the 40 subject-hemispheres, 86.5–96.0% of target vertices (mean 92.7%) received exactly one source value. The remaining vertices averaged a mean of 2.10 source values. Most O2-FS template values are therefore a single native sample, not a weighted average. This explains why template mapping adds little smoothing. The slightly lower fine-scale correlation is plausibly due to the discrete nearest-vertex assignment, compared with O3's continuous barycentric interpolation; this is not verified.

This mapping also accounts for the earlier failed fsaverage coordinate validation (95.15%). About 7.3% of target vertices hold the average of 2 or more native samples, where coordinate averaging and MD averaging do not commute; the remaining single-source vertices pass. The amendment-d statement that "template values are weighted averages of several native points" therefore applies to that minority of vertices, not to all of them.

## Supplementary illustration: insula projection (`FigS_insula_projection_example.png/.pdf`)

**Example.** D0124 lh, native vertex 74732 (insula, white-surface valence 6). The O2-FS pial-end error is 5.14 mm, and the white-surface normal is 90° from the white→pial vertex vector. The first insula entry in the top-20 list, D0232 rh 80573, was not used: it is a valence-3 spike vertex, and only 0.007% of cortex vertices have valence 3, so it is not representative.

**(a) Coronal slice through the white vertex.** The O2-FS path leaves the plane by up to 3.3 mm. It appears as a short stub ending in white matter. The O3 column, the one whose white endpoint is 0.06 mm from the vertex, runs from white to the pial vertex.

**(b) Oblique slice containing the O2-FS projection** (tilted 79° from coronal). The projection runs 5 mm along the normal into white matter, roughly perpendicular to the true white→pial direction.

Both panels show white and pial contours as plane–mesh intersections on nu.mgz.

## Four-panel figure (`FigS_sampling_geometry.png/.pdf`, caption in `FigS_sampling_geometry.caption.txt`)

- (a) Exact pial-end error by curvature bin, sulcal and gyral shown separately.
- (b) Ribbon containment by depth.
- (c) Blurred GM purity by depth (FWHM 2.12 mm).
- (d) White-noise correlation by geodesic distance.

The caption states that ribbon containment near the boundaries is affected by the 1 mm voxel discretisation of the labels and is not used as an accuracy measure.

## Age prediction: O2-FS vs O3 full 21-depth columns (`age_prediction_o2fs_vs_o3_*.csv`)

**Set-up.** The R6 PRE-NM pipeline was reused unchanged (`validation_pre_nm/task3/scripts/pre_common.py`):

- CN193 cohort, 20 repeats × 5 outer folds, 5 inner folds.
- Primary covariates, log-MD, R-col-full kernel, adaptive alpha grid.
- R6 `stores_and_metrics` and the two-sided paired subject bootstrap (10,000 draws).

O2-FS features are `log(X_o2fs_ico4_md)` aligned to the R6 source rows, built with the same recipe as `ico4_log.npy` (checked on O3, difference 1.8e-15). In every repeat the O3 refit reproduced the stored R6 R-col-full predictions to 7e-15.

| | ΔR² over covariates (95% CI) | MAE | r |
|---|---|---|---|
| O3 | 0.560 (0.482–0.641) | 5.40 y | 0.752 |
| O2-FS | 0.546 (0.470–0.625) | 5.58 y | 0.742 |
| O2-FS − O3 | −0.014 (−0.038 to 0.008), p = 0.24 | | |

## Depth contrast with O2-FS profiles (`depth_contrast_o2fs_vs_o3.csv`)

**Set-up.** The R9 contrast is outer 20–35% minus inner 65–80%, using the R9 code (`figure6_modeling/depth_contrast_r9.py`) with the same:

- participants (CN193), 4,517-node mask and covariates (sex, mean O3 thickness);
- Models A and B (B adds the ribbon mean R), with HC3 standard errors;
- bootstrap (seed 1969, 10,000 draws).

The O2-FS profiles come from the frozen O2-FS ico4 matrix (`X_o2fs_ico4_md.npy`, same subject order as the O3 matrix). The same code applied to the O3 matrix reproduces the stored R9 betas to 4e-11. Because n and seed are identical, the bootstrap is paired with the stored O3 draws.

Age slopes are in 1e-3 mm²/s per decade:

| model, bands | O3 | O2-FS | O2-FS − O3 (paired 95% CI) |
|---|---|---|---|
| A, original | 0.0178 (0.0144–0.0212) | 0.0175 (0.0139–0.0210) | −0.0003 (−0.0011 to 0.0005) |
| B, original | 0.0077 (0.0050–0.0104) | 0.0073 (0.0045–0.0102) | −0.0004 (−0.0011 to 0.0003) |
| A, shifted 25–40/60–75 | 0.0134 | 0.0133 | −0.0001 (−0.0007 to 0.0005) |
| B, shifted | 0.0057 | 0.0055 | −0.0001 (−0.0007 to 0.0004) |

The outer-layer age effect holds under both sampling methods, with nearly identical slopes (all p < 1e-4).

## O2-Column vs O3: why 320 → 293

**Where the rule is defined.** `analysis_results/figure2/full_cohort.py` (inventory stage); the output is `results/qc/template_registration_comparison/figure2_full_cohort_fsaverage/candidate_inventory.csv`.

**Steps.**

1. There are 327 candidate subject folders.
2. Seven are excluded: 5 for registration QC failure (D0128, D0163, D0248, D0296, D0388) and 2 for missing O3 profiles. This leaves the 320 included subjects, which all have O2-FS.
3. A subject has O2-Column only if, for both hemispheres, either an existing O2-Column fsaverage profile or an archived legacy native-column mapping (`archive/legacy_pipeline/native_column_fsaverage/<subject>/<hemi>/regions/*_native_to_fsaverage.csv.gz`) exists. 293 subjects meet this rule (50 existing plus 243 regenerated from the archive).

**The 27 without O2-Column inputs.** They are D0102 and the consecutive block D0178–D0211 (D0178, D0180, D0183, D0186, D0187, D0189–D0192, D0194, D0195, D0197–D0211). Their exclusion is a data-availability rule (no archived native-column inputs), not a quality filter. 17 of the 27 are in the CN193 cohort.

## Source of the Figure 2 method-agreement numbers (O3 vs O2-FS)

**Values.** The quoted values are found and match exactly. They come from `/mnt/newStor/paros/paros_WORK/xintong/results/qc/template_registration_comparison/figure2_full_cohort_fsaverage/max_available/subject_summary.csv`, written by `analysis_results/figure2/full_cohort.py aggregate` (metrics from `figure2_method_comparison.py`). Each value is the median over 320 subjects of the per-subject median over all pairwise-valid fsaverage vertices from both hemispheres.

| metric | median | IQR | 95% CI (subject bootstrap of the median) |
|---|---|---|---|
| profile r | 0.8738 | 0.842–0.906 | 0.869–0.881 |
| snMAE | 16.55% | 14.73–18.38% | 16.16–17.07% |
| curvature–MAE Spearman ρ | 0.0424 | 0.024–0.060 | 0.039–0.046 (Wilcoxon vs 0: p = 2.8e-51) |

In the common cohort (n = 293), the corresponding values are r 0.872, snMAE 16.50% and ρ 0.042. For O2-Column vs O3 (n = 293), they are r 0.9968, snMAE 1.73% and ρ 0.0035.

**Definitions.** Computed per fsaverage vertex over its 21-depth profile; `figure2_method_comparison.py`, `calculate_vertex_metrics`.

- **profile r**: Pearson correlation between the O3 and O2-FS 21-depth profiles at that vertex.
- **profile MAE**: mean over depths of |MD_O2-FS − MD_O3|.
- **snMAE (symmetric normalised MAE, %)**: 200 × MAE / (median_depth|MD_O3| + median_depth|MD_O2-FS|), i.e. the MAE as a percentage of the mean of the two profiles' median MD. It is undefined where that denominator is 0.
- **Curvature ρ**: within-subject Spearman correlation across vertices between profile MAE and absolute mean curvature. The curvature is the subject's native `?h.curv`, mapped to fsaverage as the barycentric-weighted mean of |curv| using the O3 column weights ("shared barycentric", `figure2/curvature/map_barycentric_curvature.py`). The reported ρ is the median over subjects.

**Relation to the present check.** snMAE measures how different the depth profiles are, not how accurate the geometry is. The age-prediction and depth-contrast results above show that the 16.5% profile difference leaves the age effects nearly unchanged.
