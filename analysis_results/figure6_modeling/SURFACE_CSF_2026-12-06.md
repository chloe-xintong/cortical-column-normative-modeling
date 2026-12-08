# Surface-based CSF estimate (清单 B; 2026-12-06; post hoc, descriptive; written before any run)

Motivation: FAST on 1 mm T1 may underestimate sub-voxel CSF deep in sulci. A9 and V2 both rely on FAST, so "the ageing
effect is unrelated to CSF increase" cannot fully exclude CSF. Order: post-hoc e, f committed → g → B.
Cohort: frozen 193 CN; nodes: 4,687 template nodes, analyses on the 4,517-node R9 mask unless stated.

## B1 Surface-based CSF fraction on the DWI grid

Method: indicator-volume supersampling (Toblerone is not installed; not used).
- For every DWI voxel (DWI grid of `md_image`), 4 × 4 × 4 sub-samples (0.25 mm on the 1 mm DWI grid) are mapped to
  conformed-T1 tkr RAS with the stored bbregister transform (`dwi_to_t1_voxel_matrix`, as V2).
- A sub-sample is **outside pial** if: within 2 mm of either hemisphere's `?h.pial` — sign of (p − nearest pial vertex)
  · outward vertex normal > 0; farther than 2 mm — `aseg.mgz` label (nearest voxel) is 0 (unknown) or 24 (CSF).
- **CSF indicator** = outside pial AND inside FreeSurfer `brainmask.mgz` (> 0) AND `aseg.mgz` label not in the
  non-cerebral tissue list {7, 8, 46, 47 (cerebellum), 16 (brainstem), 28, 60 (ventral DC), 85 (optic chiasm)}.
  Outside pial therefore means CSF; skull/scalp (outside brainmask) and cerebellum/brainstem are not CSF.
  Ventricles are inside pial and are not counted.
- DWI-voxel CSF fraction = mean of the 64 sub-sample indicators.
- Blur with the V2 primary kernel (kernel_calibration.json, primary: 1.322 mm Gaussian FWHM, effective FWHM 2.12 mm),
  plain Gaussian filter on the DWI grid (the fraction is defined everywhere; no normalized convolution).

## B2 Surface CSF mixing per node and its age slope

- Sample the blurred fraction along the stored O3 columns (`sample_saved_columns`, linear interpolation), all 21
  depths; save per participant × node × depth (`outputs/surface_csf/subjects/<id>.npz`) and the stacked array
  (`outputs/surface_csf/surface_csf_by_subject_depth.npy`, 193 × 4,687 × 21).
- Outer-band mixing per node = mean over depths 0–7 (0–35%), as A9 (valid geometry at all 8 depths required).
- Age slope per node: OLS on age (per year), no other covariates (as `compute_a9_csf_predictor.py`), all 193 CN.
  Saved: `outputs/surface_csf/surface_csf_slope_map.csv` (node_position, slope, n) and
  `outputs/surface_csf/surface_csf_outer_by_subject.npy` (193 × 4,687).

## B3 A9 redone with the surface CSF slope map

Outcomes: A8 node Δ(55→75) PC1–3 (`a8_node_delta_point.csv`; bootstrap draws `a8_bootstrap/`) and R9 node slopes
(models A, B; `outputs/r9_node_strata`, R9_NODE_STRATA_2026-12-06.md).
- Spearman correlation with the surface CSF slope map (raw and DK-demeaned), bootstrap CI (A8: its 2,000 draws;
  R9: the 2,000 refits), spin p (1,000 rotations, `run_a9.spin_maps`, seed 20261209).
- Quintiles of the surface CSF slope (fixed bins, node index as tie breaker), as A9. This replaces panel (a) of 5G.
- Partial correlation with template sulc: residualize the outcome map and sulc on (surface CSF slope, local mean
  thickness of 193 CN) by OLS with intercept over the nodes; Spearman of the two residual maps; spin test with the
  sulc residual map rotated (the residualization is not repeated per rotation).
- Node set: 4,517 R9-mask nodes for all outcomes (A8 maps restricted to them).

## B4 Surface vs FAST CSF slope maps

Spearman correlation of the two slope maps (spin p as above); mean of each map within sulc quintiles and their
difference (surface − FAST) with bootstrap CI (participant bootstrap of both slope maps, 2,000 draws, seed 1969).

## B5 (optional) V2 with surface-based tissue fractions — deferred; not run unless requested.

## B6 Joint regression (conservative lower bound)

Per node and depth: MD (10⁻³ mm²/s) ~ age/10 + sex + local node thickness + surface CSF mixing at that node and depth
(B2, per participant). Report (i) the depth-wise whole-cortex age slope (mean over nodes of node slopes) with and
without the CSF term; (ii) the R9 depth contrast age slope at node level (models A, B) with the CSF term added
(outer and inner bands each adjusted by their own band-mean CSF mixing), whole-cortex mean of node slopes; side by side
with the unadjusted results. Participant bootstrap (2,000, seed 1969) for the whole-cortex means. No normative model is
refitted. Note: part of the CSF increase is itself a consequence of atrophy, so adjusting for it removes some real
tissue ageing; the adjusted result is a conservative lower bound.

## Reporting note (2026-12-08, after B3 results were seen)

- B3 correlations: inference uses spin p (and post hoc BH q, `b3_correlations_with_q.csv`); the bootstrap CI is not
  reported. Reason: the CI pairs the fixed observed CSF slope map with each bootstrap outcome map, whose extra
  resampling noise attenuates ρ toward 0, so the percentile interval is shifted toward 0 and not centred on the
  point estimate (e.g. A8 PC1, ρ = −0.181, interval −0.189 to −0.114).
- B3 quintiles: CIs are kept; their asymmetry around the point value comes from the A8 bootstrap distribution itself
  (the same asymmetry is present in A9), and this is stated in the figure caption.
- Display: Fig 5d uses the surface-based CSF quintiles; the FAST-based version moves to S5-8, with the B6 depth-wise
  ratio (CSF-adjusted / unadjusted slope, bootstrap CI) as an added panel.
