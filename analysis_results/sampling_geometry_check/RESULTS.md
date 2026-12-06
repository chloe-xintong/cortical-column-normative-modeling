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

The mapping therefore does not add measurable spatial correlation. Its averaging effect appears only as a small variance reduction. The lower adjacent-vertex correlation for O2-FS is likely due to the discrete source-to-target vertex assignment in the template mapping, in contrast to O3's continuous barycentric columns. This is an inference that has not been verified.
