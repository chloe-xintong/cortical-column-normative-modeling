# Step 2 amended coordinate validation: stopped (2026-12-06)

The Step-2 amendment was committed before these calculations (`3194e51`). Only the two validation subjects, D0184 and D0086, were used. No endpoint, ribbon, blur, noise, or age-prediction analysis was run after the failed gate.

## Original reconstructed-normal coordinate diagnosis

Across 9,957,782 finite, in-field native-surface points, 1,666 (0.01673%) had MD relative error >1e-4. Among those 1,666 points, 1.20% were within 1 mm of the DWI brain-mask edge (0.024% among all comparable points); 1.26% were in the FreeSurfer medial wall (6.29% among all points). Curvature-bin counts and rates are in `reconstruction_curvature_bins.csv`; the highest concave bin had 41/49,138 failures (0.0834%), versus 0/44,247 in the highest convex bin. Gradient-implied offset among failures: median 0.00000828 mm, 95th percentile 0.0000244 mm, maximum 0.000146 mm. Per-point failures are in `reconstruction_outliers.csv`.

## Coordinate-volume validation

Three full-field scanner-RAS coordinate NIfTIs were generated on each subject's original MD voxel grid from its NIfTI affine. Each coordinate volume and the MD volume were sampled by the same `mri_vol2surf --trgsubject fsaverage --projfrac (1-depth) --interp trilinear` command for both hemispheres and all 21 depths. The resulting coordinate triplets were converted back to DWI voxel coordinates, and the original MD was trilinearly interpolated there.

Of 13,761,698 valid fsaverage points, 13,094,248 (95.14994%) passed both relative MD error <1e-4 and gradient-implied coordinate offset <0.05 mm. The required fraction was 99.9%. There were 667,229 relative-error failures and 357,197 offset failures; the union contained 667,450 points. No valid coordinate was within one voxel cell of the field-of-view edge and none fell outside the field of view. The maximum relative error was 694.2; the median relative error among union failures was 0.00927 and their median implied offset was 0.0566 mm. Depth-level counts are in `coordinate_volume_validation_by_depth.csv`; flagged vertex/depth records are in `coordinate_volume_flagged_points.csv.gz`.

The likely reason is that the target-surface mapping interpolates *MD values* and *scanner-RAS coordinate values* separately. Trilinear MD interpolation at the mapped coordinate does not generally equal a weighted average of MD sampled at nearby native vertices. This is an inference from the complete-flow design, not a verified explanation of every failed point. The amended assertion is failed, so no subsequent step is interpreted or run.
