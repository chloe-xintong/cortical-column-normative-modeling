# O3 versus O2-FS sampling geometry (2026-12-06; fixed before computation)

This is a descriptive comparison without a pass/fail threshold. All new files go to `analysis_results/sampling_geometry_check/`; existing outputs are read only. Assert or provenance failures stop the run. The O3 columns and sampling code, and the actual O2-FS commands and depth settings, are reused. No normative model is refit.

## 1. Preparation

From the frozen 193 CN roster, draw **5 young CN and 15 older CN**, without replacement within group, using NumPy `default_rng(20261206)`. Save IDs and group. Read the original O2-FS run manifest and commands: 21 project depths 0, 0.05, …, 1; FreeSurfer `--projfrac=1-depth`, `--interp trilinear`, source subject native `white` surface, `--trgsubject fsaverage`, sphere.reg template mapping. The existing MD path maps to fsaverage inside `mri_vol2surf`; a separate `mri_surf2surf` call in the Figure 5 baseline code maps column *length*, not MD. Preserve this actual MD workflow and record it in `inputs.txt`. Project depth 0 is pial and 1 is white.

## 2. O2-FS coordinate reconstruction

Reconstruct each native-surface sample as `white vertex + projfrac × FreeSurfer thickness × outward white-surface vertex normal`, then transform surface **tkRAS** through the saved `register.dat` to the DWI volume's tkRAS and voxel coordinates. [FreeSurfer `mri_vol2surf` documentation](https://surfer.nmr.mgh.harvard.edu/fswiki/mri_vol2surf) defines projfrac as a fraction of cortical thickness along the surface normal on the default white surface; [FreeSurfer normal convention](https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferWiki/SurfaceNormal) defines the vertex normal as the normalized average of adjacent face normals; [RegisterDat](https://surfer.nmr.mgh.harvard.edu/fswiki/RegisterDat) defines the tkRAS-to-tkRAS registration matrix; [CoordinateSystems](https://surfer.nmr.mgh.harvard.edu/fswiki/CoordinateSystems) distinguishes tkRAS from scanner RAS. Confirm the exact local binary convention empirically before proceeding. On two sampled subjects, compare trilinear MD at reconstructed native coordinates with actual `mri_vol2surf` native-surface outputs before template mapping, at all 21 projfrac values. Require maximum relative difference <1e-4; otherwise stop. O3 uses its saved column coordinates.

## 3. Endpoint error

For both methods, each selected subject and ico4 node, measure the depth-0 point to the subject pial surface and depth-1 point to the subject white surface, in mm. O3 endpoints must match its stored mapped endpoints to <1e-6 mm. Report median, 95th percentile, maximum overall and by curvature bin.

## 4. Ribbon containment

Sample the subject FreeSurfer `ribbon.mgz` in T1 space at depth 0.05–0.95. Classify left/right cortical GM, WM, or outside GM. Report proportions by method, depth, and curvature bin.

## 5. Blurred tissue purity

Build GM and CSF indicator phantoms in T1 space from the subject ribbon and aseg (CSF includes aseg CSF labels and outside-brain voxels). Blur at Gaussian FWHM 2.12 mm, repeat at 1.69 mm. Trilinearly sample both methods. Report GM purity and CSF mixing median/95th percentile by depth and curvature bin, plus outer 20–35% and inner 65–80% bands.

## 6. Extra template-mapping smoothness

Generate one fixed-seed Gaussian white-noise DWI volume per subject. At depth 0.5 run the complete O3 and actual O2-FS MD workflows, including O2-FS template mapping. Compute paired-node correlation in ico4 geodesic-distance bins and report the nearest-neighbor distance (~4.2 mm) and full decay curves.

For steps 3–5, use fsaverage mean curvature at retained ico4 vertices: split by sign (convex/concave), take quintiles of absolute curvature in each sign, and split the top quintile into 80–90%, 90–99%, and >99%. Record node counts per bin.

## Age prediction comparison

On all 193 CN, compare O2-FS versus O3 **full 21-depth columns** using the R6 unified representation analysis: identical roster, outer 5 folds × 20 repeats, inner 5 folds, covariates, log-MD transform, and adaptive alpha grid. Reuse the existing R6 fitting functions and paired subject bootstrap. This prediction analysis is descriptive and writes only to the new directory.

## Outputs

Produce `inputs.txt`, scripts and metadata, `vol2surf_coordinate_validation.json`, `endpoint_error.csv`, `ribbon_containment.csv`, `blurred_purity.csv`, `noise_smoothness.csv`, and the four-panel `FigS_sampling_geometry.pdf/.png` (endpoints by curvature; ribbon containment by depth; GM purity by depth; noise correlation by distance). Report the validation, endpoint/curvature, ribbon/purity, noise, age-prediction results, and commit. No unverified numerical comparison is reported.

## Step-2 amendment (2026-12-06; commit before further calculation)

The initial reconstructed-normal-coordinate maximum-relative-error gate failed. Preserve its result; use only the two-subject native validation data for the following diagnosis before later steps: quantify the fraction with MD relative error >1e-4, their distribution at the brain-mask edge and medial wall and across the prespecified curvature bins, and the implied coordinate offset `|ΔMD| / |∇MD|` in mm (mark undefined where the local gradient vanishes). Do not run steps 3–6 during this diagnosis.

For subsequent geometry, replace the reconstructed-normal coordinates with **empirically sampled coordinates**. Build three full-field DWI volumes whose voxel-center values are scanner RAS x, y, and z from the original MD NIfTI affine. Sample each with the same `mri_vol2surf` arguments as the MD run, including `--interp trilinear`, `--projfrac=1-depth`, the native white surface and `--trgsubject fsaverage` mapping. The resulting three values are the O2-FS effective scanner-RAS coordinates. Steps 3–5 use these coordinates; reconstructed-normal coordinates remain diagnostic only.

New validation: transform the sampled coordinate triplets back to DWI voxel coordinates, trilinearly sample the original MD volume, and compare with `mri_vol2surf` MD. At least 99.9% of points must have relative error <1e-4, **and** their gradient-implied coordinate offset must be <0.05 mm. Record all exceedances and flag them in later analysis without deleting them. Separately report points affected by coordinate-volume interpolation at the DWI field-of-view edge. If this gate fails, stop and report before steps 3–6.

Where the original description says `mri_surf2surf` resampling of MD, read **the complete O2-FS workflow `mri_vol2surf --trgsubject fsaverage`**. Step 6's noise experiment uses that complete workflow, with the same target mapping done inside `mri_vol2surf`.

## Amendment d (2026-12-06; commit before further calculation)

**Reason for the previous failure.** The amended coordinate-volume validation (95.15% < 99.9%) was run on fsaverage outputs. After `--trgsubject fsaverage` mapping, each template-vertex value is a weighted average of several native sampling points. The mapped MD therefore equals an average of trilinear MD values, not trilinear MD at the averaged coordinate. That design cannot test sampling geometry, so the validation space was wrong. The threshold is not relaxed.

**Validation space.** Repeat the coordinate-volume validation on the **native surface**: the same `mri_vol2surf` arguments as O2-FS (`--mov`, `--reg`, `--srcsubject`, `--hemi`, `--projfrac=1-depth`, `--interp trilinear`, native white surface, 21 depths, two validation subjects D0184 and D0086), but **without `--trgsubject`**. Gate unchanged: at least 99.9% of points with relative MD error <1e-4 **and** gradient-implied coordinate offset <0.05 mm. Record exceedances and FOV-edge points as before. If this fails, stop.

**Steps 3–5.** O2-FS uses the native-surface sampling points measured with the coordinate volumes; O3 uses the actual sampling points on its columns. Each method's metrics are computed at its own native sampling points; no node-by-node pairing is needed. Curvature comes from the subject's own `?h.curv`. For O3, interpolate it with the barycentric weights used during column construction. Bin the curvature as in the original plan (sign, quintiles of |curvature| within sign, top quintile split into 80–90%, 90–99%, >99%), computed per subject on that subject's curvature. Compare the two methods' distributions within each bin. This replaces the fsaverage-mean-curvature-at-ico4-node binning for steps 3–5.

**Step 6.** O2-FS uses the complete workflow including `--trgsubject fsaverage`. The averaging introduced by template mapping is quantified as extra smoothing; this is what step 6 tests.
