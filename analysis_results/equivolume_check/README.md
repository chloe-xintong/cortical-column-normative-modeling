# Equivolume versus equidistant sampling

Columns and endpoints are unchanged. Each column uses the subject-native pial and white surfaces, mapped to fsaverage-indexed vertices; the surface_tools area formula uses matching subject-native surface areas without smoothing. The original surface_tools function is MIT licensed.

## Formula and resampling checks

Linear-area volume error: 8.44e-15 (<1e-10).
Equal-depth resampling: 193 subjects, max absolute MD difference 1.16e-10, finite-mask mismatches 0 (<1e-8 requirement).

## Geometry displacement by depth (mm)

|   depth_index |   median_mm |   p95_mm |   p95_over_fwhm |   max_mm |
|--------------:|------------:|---------:|----------------:|---------:|
|             0 |      0      |   0      |          0      |   0      |
|             1 |      0.0292 |   0.1748 |          0.0825 |   0.9246 |
|             2 |      0.0556 |   0.281  |          0.1325 |   1.2203 |
|             3 |      0.079  |   0.3502 |          0.1652 |   1.3935 |
|             4 |      0.0995 |   0.396  |          0.1868 |   1.4868 |
|             5 |      0.1169 |   0.4257 |          0.2008 |   1.5282 |
|             6 |      0.1313 |   0.4446 |          0.2097 |   1.5327 |
|             7 |      0.1426 |   0.4556 |          0.2149 |   1.5089 |
|             8 |      0.1508 |   0.461  |          0.2175 |   1.4628 |
|             9 |      0.1558 |   0.4621 |          0.218  |   1.3983 |
|            10 |      0.1575 |   0.4594 |          0.2167 |   1.422  |
|            11 |      0.1561 |   0.4524 |          0.2134 |   1.5004 |
|            12 |      0.1515 |   0.4403 |          0.2077 |   1.5602 |
|            13 |      0.1438 |   0.4228 |          0.1994 |   1.5979 |
|            14 |      0.1327 |   0.4001 |          0.1887 |   1.6087 |
|            15 |      0.1184 |   0.3706 |          0.1748 |   1.5859 |
|            16 |      0.101  |   0.3326 |          0.1569 |   1.5197 |
|            17 |      0.0804 |   0.2825 |          0.1333 |   1.3937 |
|            18 |      0.0567 |   0.2155 |          0.1016 |   1.178  |
|            19 |      0.0299 |   0.1247 |          0.0588 |   0.8045 |
|            20 |      0      |   0      |          0      |   0      |

DWI voxel sizes are 1 × 1 × 1 mm in all 193 subjects; effective FWHM is 2.12 mm. Maximum depthwise p95 displacement is 0.462 mm (0.218 × FWHM).

## Agreement versus O3–O2-Column benchmark

| comparison                | metric                 |   estimate |     ci_low |    ci_high |
|:--------------------------|:-----------------------|-----------:|-----------:|-----------:|
| equivolume_vs_equidistant | median_profile_r       |   0.991814 |   0.991549 |   0.992009 |
| equivolume_vs_equidistant | median_snmae_pct       |   1.99596  |   1.94049  |   2.04949  |
| equivolume_vs_equidistant | curvature_mae_spearman |   0.069187 |   0.054834 |   0.076338 |
| O3_vs_O2_Column_reference | median_profile_r       |   0.997    | nan        | nan        |
| O3_vs_O2_Column_reference | median_snmae_pct       |   1.7      | nan        | nan        |
| O3_vs_O2_Column_reference | curvature_mae_spearman |   0.004    | nan        | nan        |

## Key results, paired CN193 ico4 nodes

| analysis       | scheme      | model   | boundary   |   estimate |   ci_low |   ci_high | unit                  |
|:---------------|:------------|:--------|:-----------|-----------:|---------:|----------:|:----------------------|
| depth_contrast | equidistant | A       | original   |   0.017797 | 0.014532 |  0.021228 | 1e-3 mm2/s per decade |
| depth_contrast | equidistant | B       | original   |   0.007708 | 0.005092 |  0.010465 | 1e-3 mm2/s per decade |
| depth_contrast | equivolume  | A       | original   |   0.017624 | 0.014346 |  0.021072 | 1e-3 mm2/s per decade |
| depth_contrast | equivolume  | B       | original   |   0.007731 | 0.005126 |  0.010508 | 1e-3 mm2/s per decade |

| scheme      |   component |   explained_variance_ratio |   ci_low |   ci_high |   loading_correlation_with_equidistant |   loading_corr_ci_low |   loading_corr_ci_high |
|:------------|------------:|---------------------------:|---------:|----------:|---------------------------------------:|----------------------:|-----------------------:|
| equidistant |           1 |                   0.784393 | 0.781181 |  0.78735  |                               1        |              1        |               1        |
| equidistant |           2 |                   0.170004 | 0.167675 |  0.172462 |                               1        |              1        |               1        |
| equidistant |           3 |                   0.029854 | 0.029298 |  0.030425 |                               1        |              1        |               1        |
| equivolume  |           1 |                   0.792221 | 0.789154 |  0.79518  |                               0.999469 |              0.999411 |               0.999526 |
| equivolume  |           2 |                   0.161877 | 0.159585 |  0.164192 |                               0.997433 |              0.997266 |               0.997588 |
| equivolume  |           3 |                   0.029663 | 0.02911  |  0.030225 |                               0.993982 |              0.993548 |               0.994407 |

Thickness partial R² peaks:

| scheme      |   depth_index |   partial_r2 |   ci_low |   ci_high |
|:------------|--------------:|-------------:|---------:|----------:|
| equivolume  |            11 |     0.029577 | 0.02737  |  0.03184  |
| equidistant |             9 |     0.043503 | 0.040615 |  0.046403 |

## Prespecified decision

{
  "geometry_displacement_pass": true,
  "agreement_pass": false,
  "depth_contrast_pass": true,
  "pca_loading_pass": true,
  "equivalence_claim_allowed": false,
  "r_shortfall": 0.005186413928054745,
  "snmae_excess_pct_points": 0.29595844909968005
}

**The prespecified equivalence statement is not supported.** The profile correlation falls short of 0.997 by 0.0052 and snMAE exceeds 1.7% by 0.296 percentage points. Geometry, depth contrasts, and PC1/PC2 loading correlations meet their respective gates.

PCA and thickness comparisons here apply Figure 3 methods to the same CN193 ico4 nodes for both sampling schemes. They are sampling-scheme sensitivity results, not a rerun of the original full-resolution Figure 3 cohort.

The referenced `figure_style_requirements.md` was not present in the repository at rendering time; the four requested panels and output formats were produced with the repository's existing Matplotlib conventions. Figure styling should be checked against that file if it becomes available.
