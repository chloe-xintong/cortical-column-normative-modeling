# Baseline-method comparison: age information (ridge) — record (2026-12-08; written and committed before any run)

Question: compared with common practice in the field, how much more age information do column profiles carry?

## 0. Order, estimator rule, disclosure

- **Estimator (fixed now, before any S3-6 result exists; S3-6 record `alpha_grid_sensitivity/PLAN.md`, commit 9c61671;
  S3-6 array job 379189 is running and no output has been summarised or viewed):**
  - S3-6 "not sensitive" → original R6 estimator (`pre_common.select_alpha`, initial grid 1e-3…1e3, ≤ 2 expansions).
  - S3-6 "sensitive" → extended estimator (same logic, no expansion limit, bounds 1e-12…1e6, null-space cutoff as in
    S3-6) for **every** representation in this table, including the reused ones (O1, O2, B2a, B4), which are then refitted.
  This rule is not changed after the S3-6 result.
- **Disclosure.** Already seen before this design: ΔR² of the column profile (O1, 0.560), the DK regional mean (B2a,
  0.458) and the vol2surf (O2-FS) 21-depth profile (B4, 0.546, `sampling_geometry_check`). Not yet computed: thickness
  (B1a, B1b), single-depth MD (B3a, B3b), volumetric regional MD (B2b), the combination (B5), O3, and all equal-dimension
  versions of the new representations. The comparison family C1–C6 is new and was designed after some representation
  results were seen.
- Existing outputs are not overwritten; all new files go to `analysis_results/baseline_methods/`. Commit new/changed files only; no push.

## 1. Common settings (identical to the existing representation comparison, R6)

- 193 CN (`pre_common.cohort()`); R6 nested CV: outer 5 folds × 20 repeats, inner 5 folds, age-stratified, R6 seeds
  (`pre_common.splits`); α selected by pooled inner-validation MSE with the estimator of section 0.
- Covariates: intercept, sex, coverage fraction (primary version only; the same for thickness representations).
- Metric: out-of-fold ΔR² relative to the covariate-only model (R6 `stores_and_metrics`: subject losses averaged over
  20 repeats).
- CI: participant bootstrap, 10,000 draws, seed 20261202 (as Holm38); paired for differences.
- Features: train-only imputation (train mean), covariate residualization and z-scoring within each training fold
  (`pre_common.streaming_kernel` / `transform`); concatenated representations (B5, O3) are standardized per feature
  after concatenation, inside the fold.
- Dual-form ridge (n × n Gram matrix; `ridge_predictions`, or the S3-6 cutoff variant under the extended estimator).
- Reused values are checked against the new fit or the stored OOF; any mismatch → stop and report.

## 2. Representations

| ID | Representation | Features | Source / construction |
|---|---|---|---|
| B1a | Cortical thickness, DK 68 | 68 | FreeSurfer `stats/?h.aparc.stats` ThickAvg per region (68 DK regions in the R6 DK order) |
| B1b | Cortical thickness, ico4 nodes | 4,687 | `?h.thickness` → fsaverage with `mri_surf2surf --srcsubject <id> --trgsubject fsaverage --hemi ?h --sval <id>/surf/?h.thickness --tval <out>` (sphere.reg, no `--fwhm`, default map method); values at the 4,687 ico4 node vertices; a node is NaN for a subject where that subject's MD column at the node is all NaN (same exclusions as MD) |
| B2a | Regional mean MD (column-derived) | 68 | existing R6 `R-reg-mean` (0.458); setting identity checked |
| B2b | Regional mean MD (volumetric) | 68 | DWI grid of `md_image`; each DWI voxel centre mapped to the conformed T1 with the stored bbregister transform (`v2sim/common.dwi_to_t1_voxel_matrix`), nearest-voxel `mri/aparc+aseg.mgz` label; region value = log(mean MD over voxels with labels 1001–1035 / 2001–2035, 68 DK regions) |
| B3a | vol2surf single depth (projfrac 0.5), nodes | 4,687 | O2-FS ico4 matrix (`X_o2fs_ico4_md.npy`, same as B4) at depth 0.5 (index 10; O2-FS `--projfrac = 1 − depth` = 0.5, all other O2-FS settings); log MD; R6 source rows as `sampling_geometry_check/scripts/age_prediction_o2fs.py` |
| B3b | vol2surf single depth, DK mean | 68 | B3a averaged over the nodes of each DK region (node labels from the R6/task6 node metadata; NaN-aware mean) |
| B4 | vol2surf 21-depth profile | 4,687 × 21 | existing O2-FS result (0.546, `sampling_geometry_check/age_prediction_o2fs_vs_o3_*.csv`); verified to use the same 193 CN, R6 folds and seeds (its O3 refit reproduced R6 to 7e-15) |
| B5 | Thickness DK + volumetric regional MD | 136 | B1a ‖ B2b |
| O1 | Column profile, 21 points | 4,687 × 21 | existing R6 `R-col-full` (0.560) |
| O2 | Column profile PCA-3 | 4,687 × 3 | existing R6 `R-col-pca-3` |
| O3 | Column profile + node thickness | 4,687 × 22 | O1 ‖ B1b |

Under the extended estimator the reused ones are refitted (section 0).

## 3. Equal-dimension versions

For every representation, PCA inside every training set (each inner and outer training set): `equal_dim/run_equal_dim.py::reduce`
(eigendecomposition of the training kernel block, project all rows). Main k = 50; k = 20 descriptive. Otherwise as section 1.
(O2 has 3 features and B-representations with 68 features have ≥ 50; O2 is not reduced and is listed as is.)

## 4. Prespecified comparison family (Holm over C1–C6)

Paired bootstrap differences "A − B" of ΔR²; p as Holm38 (`summarize.comparison`, test = superiority, one-sided:
(1 + #{b ≤ 0}) / 10,001); Holm over the six p values.

| ID | Comparison |
|---|---|
| C1 | O1 − B1b |
| C2 | O1 − B1a |
| C3 | O1 − B2b |
| C4 | O1 − B3a |
| C5 | O1 − B5 |
| C6 | O3 − B1b |

Labelled "new comparison family, designed after seeing some representation results" (section 0).
Descriptive only (not in the family): O1 − B4; B2a − B2b (two-sided bootstrap p, as Holm32).

## 5. Judgement rules (per C1–C6)

- **"More information"**: main version Holm p < 0.05 and 95% CI excludes 0; and the k = 50 version has the same direction
  with a 95% CI excluding 0.
- **"Better in main analysis, same direction at equal dimension"**: main as above; k = 50 same direction, CI includes 0.
- **"Difference may come from dimension or estimation efficiency"**: main significant; k = 50 opposite direction.
- **"No detectable difference"**: main Holm p ≥ 0.05.
- A main result with Holm p < 0.05 but a 95% CI including 0 fits none of these and is reported as such.
k = 20 is descriptive only.

## 6. Outputs

1. `baseline_comparison.csv`: per representation, ΔR² and 95% CI for main, k = 50, k = 20; selected-α distribution
   (fraction of folds at the grid boundary); number of features.
2. `baseline_contrasts.csv`: C1–C6 difference, CI, raw p, Holm p, judgement; plus the two descriptive comparisons.
3. `FigS_baseline_methods.pdf/png`: points + 95% CI ordered by main ΔR²; equal-dimension versions as open markers side
   by side; colours from the shared plotting module.
4. `RESULTS.md`: judgement per section 5, item by item, no further interpretation.

## 7. Revision 1 (2026-12-08): same-layer comparisons only. Written and committed before any ridge run

Reason: C2, C3 and C5 compare a node-level column profile with region-level baselines. That mixes representation with
spatial scale. From now on, comparisons are made only within the same layer. When this revision was written, only the
feature-building step (`build_subject.py`) had run. No ridge fit, ΔR² or contrast in this directory had been computed.
The S3-6 result (Not sensitive; f5e869d) is known, so the estimator is the original R6 rule (section 0) and the reused
values are not refitted.

### 7.1 Added representations

| ID | Representation | Features | Source / construction |
|---|---|---|---|
| B6 | Column-derived DK profile | 68 × 21 | existing R6 `R-reg-prof` (column samples averaged within each DK region at each depth; ΔR² already seen in R6) |
| B7 | DK thickness + column-derived DK profile | 68 × 22 | B1a ‖ B6; standardized per feature after concatenation, inside the fold |

Sections 1–3 apply unchanged (equal-dimension k = 50 main, k = 20 descriptive; B6 and B7 are reduced like the other representations).

### 7.2 Comparison family (replaces section 4; Holm over these six)

| ID | Layer | Comparison |
|---|---|---|
| R1 | Region (DK 68) | B6 − B2b (column-derived DK profile vs conventional volumetric DK MD) |
| R2 | Region (DK 68) | B6 − B1a (column-derived DK profile vs DK thickness) |
| N1 | Node (ico4 4,687) | O1 − B3a (column profile vs vol2surf projfrac 0.5) |
| N2 | Node (ico4 4,687) | O1 − B1b (column profile vs node thickness) |
| I1 | Region, increment | B7 − B1a (thickness + profile vs thickness alone) |
| I2 | Node, increment | O3 − B1b (thickness + profile vs thickness alone) |

The test, p and Holm are as in section 4. The judgement rules (section 5) apply to R1–I2. The old C1–C6 are withdrawn.
There are no cross-layer contrasts: no node-level representation is compared with a region-level one.

Descriptive, not in the family, and same-layer only: O1 − B4 (node); B2a − B2b and B5 − B1a (region); B6 − B3b (region).
B2a, B3b, B4, B5 and O2 are still reported in `baseline_comparison.csv`.

### 7.3 Output changes

`baseline_contrasts.csv` lists R1–I2, then the descriptive contrasts. `FigS_baseline_methods` groups the representations
into a region panel and a node panel, and orders each panel by main ΔR².
