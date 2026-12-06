# V2 amendment c (2026-12-06; after the null tests passed, before any formal simulation)

Fixed by the user after the null tests passed (`outputs/v2_simulation/null_tests.json`: all four null conditions,
max |slope| = 0, max |MD_sim − D_GM| = 0) and before any formal (non-null) V2 condition was run or viewed.

## Version B: unchanged, plus one descriptive sensitivity analysis

Version B stays as in `V2_AMENDMENT_2026-12-06b.md` (`f1b6cbf`). Some DWI b0 brain masks are much larger than the
tissue support W, so many voxels are set to pure CSF in B. Descriptive sensitivity analysis: exclude participants
whose number of voxels inside the original b0 mask and outside W exceeds 3 × the median over all 193
(median 114,651; threshold 343,953), and report version B again. Determined from the null-stage metadata only;
the excluded set is fixed here:

| participant | voxels inside mask, outside W |
|---|---|
| D0360 | 1,286,917 |
| D0113 | 813,948 |
| D0236 | 698,934 |
| D0417 | 688,925 |
| D0228 | 585,061 |
| D0100 | 415,502 |

This analysis is descriptive, does not replace the primary B result, and does not change any decision rule.

## Kernel calibration (implementation note)

Kernels: median of 18 individual kernels (amendment b). Each individual kernel is interpolated between the two grid
points bracketing the target; small kernels (≤ 0.6 mm) sit on a flat plateau at the resampling-only FWHM (≈ 1.31 mm)
with AFNI noise in the 4th decimal, so whole-curve monotonicity is not required. Result (`kernel_calibration.json`):

| target | median kernel (individual range, SD) | measured effective FWHM with median kernel: median (range) |
|---|---|---|
| 2.12 mm | 1.322 mm (1.307–1.345, 0.010) | 2.118 mm (2.084–2.152) |
| 1.69 mm | 1.105 mm (1.079–1.127, 0.012) | 1.689 mm (1.657–1.731) |
