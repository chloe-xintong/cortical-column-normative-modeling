# NM-PCA preregistration (2026-12-03)

Status: fixed before any new NM-PCA A or C computation. Source plan: user instruction dated 2026-12-03. Existing PCA-N and Z2 models, cohort and covariates are unchanged. Outputs go only to new `aging_T/` and `clinical_Z/` directories. PC2 is multiplied by **−1** in every new score, loading, trajectory and map: the frozen basis has outer (depths 0–6) mean loading −0.206 and inner (14–20) +0.242, so this makes positive PC2 mean outer MD relatively higher. Original files remain untouched.

## Prior-result disclosure

Already seen before this registration: older CN PC1 T by V4 age band (0.07, 0.20, 0.39), young/older anchored ratios (0.38, −0.14, −0.80), projection-residual rise 0.0028 per decade, M01u older-CN T band means (outer 0.21, middle 0.08, inner 0.05), and the R9 depth-contrast results. Overlapping A1/A2 findings are descriptive confirmation, not new tests. Earlier Figure 7 ΔMD/Warped BLR burden, group and cognition results have been seen and are superseded. Task 6 showed AD T > 2 at 11.8%. Existing `fig7_r7/` contains patient M01u Z results. Repository inspection found no patient or other nonreference **PCA-N/Z2** deviation output; PCA-N outputs contain only young and older CN. Existing Z2 calibration was seen, but no Z2 mean-function age trajectory output was found or viewed before this registration. These statements concern the inspected repository, not an unverifiable history outside it.

## A: aging

**A1** Use young-CN LOO T and older-CN young-reference T. Read age bands from V4 configuration. Average valid nodes within participant, then participants within each band and PC. **A2** In older CN, OLS of participant whole-cortex T on age for each PC; report slopes per decade. PC2 versus R9 direction is descriptive.

**A3** Use 2,000 stratified, two-sample bootstrap replicates for A1/A2/A4/A5 (seed 20261203). Resample 37 young and 156 older CN separately with replacement. Re-estimate the 21 × 21 basis and refit young reference including 5 mm pooling on every replicate; score older CN. Match the new 3 components to frozen loadings by maximum absolute loading correlation (one-to-one assignment), then align signs and apply the PC2 convention. Use percentile 95% intervals throughout. Compute young LOO T within each replicate for A1.

**A4** For each of 68 DK regions × 3 PCs, calculate older-CN region-mean T and bootstrap 95% CI. For 204 two-sided tests against zero use bootstrap-tail p values and BH-FDR q < 0.05. This is supplementary; A8 is the principal regional inference. **A5** Plot older-CN node-mean T for each PC and bootstrap SD maps. Report cortex-median node SD and observed across-node map SD divided by median node SD. Maps are illustrative, with no node-level inference.

**A6** Project the three mean PC deviations through the basis into 21 depths, aggregate depths 0–6, 7–13 and 14–20, and show alongside the frozen M01u band results. Plot existing projection-residual age trend in the same supplementary figure. **A7** Preserve original N2 raw-MD analysis and its 156 older CN. Parallel T version: PC1/PC2 node T age-slope maps, demean within DK region, 1,000 split-half repeats and age-permutation null (seed 20261204); split the young reference too, as in original N2. Lower-priority all-CN version: use A8 Δ maps, refit Z2 separately in each half for 200 repeats (seed 20261205). At registration the original N2 has no result output in the inspected repository.

**A8** Fit the existing Z2 mean function on all CN with fixed 5 mm kernel, existing age spline knots and age-varying variance; set other covariates to CN means and sex to the mean of the two sex levels. Plot whole-cortex PC mean functions over the observed CN age range with 95% bands and reconstruct outer/middle/inner depth-band trajectories. Define Δ = μ(75) − μ(55), then divide at each node/PC by its young-CN score SD to obtain T-equivalent units. Stratified young/older CN bootstrap: 2,000 replicates (seed 20261206), refit basis with matching/sign alignment and Z2 with fixed spline knots each time. Give DK 68 × 3 regional Δ and percentile CI; two-sided bootstrap-tail p values and BH-FDR q < 0.05 across 204 tests. Plot three node Δ and bootstrap SD maps; report cortex-median SD and its ratio to A5 median SD. Compare directions with A1 and R9 descriptively only. No Z2 residual is used for aging.

Reports must give group counts, D0343 invalid-sex-code exclusion, methods, figures, commit hash and deviations. Stop after A1–A8 report.

## B: R7-B revision, fixed before clinical results

The original R7 in `analysis_results/figure6_modeling/PREREGISTRATION.md` governs unlisted details. The prior-result disclosure above applies. R7-B is subject to user confirmation before clinical computation.

**B1–B3.** CN receive 5-fold age-stratified OOF Z2 scores; other participants are scored with Z2 fit on all CN, 5 mm pooling. Each valid node has three PC Z scores, with the PC2 sign above. QC pass, coverage ≥95%, exclude D0271/D0285 and D0343 (invalid sex), use ages 50–78. G = older CN + MCI + AD. C = G + Other/Impaired + Unknown with Global Cognition Composite. Audit every exclusion before analysis. Main burden is fraction of valid node × PC scores with |Z| > 2.

**B4.** One Holm family of three p values: P1a MCI vs CN, P1b AD vs CN, burden ~ diagnosis + age + sex + valid coverage (OLS HC3); P2 cognition ~ standardized burden + age + sex + valid coverage (OLS HC3). Report adjusted group differences and standardized cognition coefficient with 95% CI, plus original R7 unadjusted median differences with participant bootstrap CI. P1b is descriptive because AD n ≈ 6.

**B5.** Secondary, CI only: PC2 positive burden (fraction of nodes with Z > 2); column burden (sum of three Z² per node, transform χ² with 3 df to signed-normal-equivalent upper-tail z_col, fraction z_col > 2). Use B4 models.

**B6.** Refit both controls in Z2 framework: DK 68 region/depth-mean log MD, no pooling; raw-scale node thickness with 5 mm pooling. Reference is all-age CN, age spline and age-varying variance; CN 5-fold OOF. As original R7, standardize each burden in older CN; compare P1a/P1b adjusted differences, P2 standardized β and MCI/AD AUC. Paired participant bootstrap, 10,000 replicates (seed 20261207), for pairwise differences and percentile CI.

**B7.** Report without changing primary conclusion: PC-specific empirical thresholds from CN OOF Z; P2 with diagnosis; P2 in G with cognition; coverage ≥98%; original depth-wise M01u Z R7 result; protocol covariate; eddy QC covariate after array 373575 completes. **B8.** Exploratory estimates/CI only, no p: each PC burden, negative burden, projection-residual group and cognition associations, cognition domains. **B9.** Select cognition 10th/50th/90th percentile nearest participant in C plus lowest-cognition AD; break ties by ID. Plot PC1 and PC2 Z > 2 node-overlap fractions by CN/MCI/AD.

Atlas stratification and clustering belong to A9/A10 for interpretation of aging, not to the clinical analyses.

## C and final protocol sensitivity

Run B only after its user confirmation and committed registration. Report estimates and 95% CI; only the three primary p values and Holm values. Clinical outputs in new `clinical_Z/`, with README, commit hash, counts and deviations. After A and C, add binary P1/P2 protocol covariate to Z2 and both controls, excluding P3/P4 (one each), rerun B4/B5; for R9 depth contrast report model-B β/CI both with protocol and in P1 alone. Summarize final five-person PRE-NM task-2 median old/new outer-minus-inner difference in between-subject SD and age-effect-year units plus signed mean difference. These are supplementary only.

## Amendment A9/A10 (2026-12-03; added after initial A0)

This amendment extends A0 to A1–A10 and STOP A to A1–A10. It is being committed **after A8 point-estimate outputs were generated and inspected**. The whole-cortex 55–75-year A8 T-equivalent point estimates already seen are PC1 +0.347, PC2 +0.217 and PC3 +0.171. No A8 bootstrap replicate, regional inference, node map or A9 stratified result has yet been generated or viewed. A9's directional prediction was fixed after those A8 point estimates, so its status is prospective only with respect to the unrun A9 comparisons and bootstrap; it is not independent of all A8 information. No threshold, binning rule or interpretation rule below will be revised in response to A9 results. A10 is registered for completeness but **execution is deferred by the user's explicit instruction**.

### A9: folding geometry and CSF change (main-text aging-mechanism analysis)

Outcome is each node's A8 Δ for PC1–PC3 in young-SD T-equivalent units. Reuse the A8 stratified CN bootstrap replicates for intervals; do not generate an independent bootstrap. Predictors, fixed before A9 results, are: fsaverage template sulc and mean curvature sampled at the first 2,562 ico4 vertices per hemisphere with medial wall removed; and the per-node slope of outer-band (0–35% relative depth) FAST `pve_0` CSF fraction on age in all CN. Individual sulc is not used for stratification. Maintain the fixed Figure 6 node order and DK 68 labels.

For each predictor, rank valid nodes and split into five equally populated quintiles, breaking ties by node index; report each bin's mean Δ and percentile 95% CI from the A8 replicates. Report Spearman correlations of Δ with each predictor, with percentile CI from the same A8 replicates and a two-sided spatial spin test using at least 1,000 Alexander-Bloch spherical rotations (seed 20261209), applying the same rotation to each predictor map and retaining the original Δ. Also calculate the correlations after subtracting the DK-region mean from both maps, using the same bootstrap and rotation procedure. Preserve hemisphere and cortical mask in the rotations; report valid-node counts and effective rotations.

The directional prediction is **positive** correlation between PC2 Δ and CSF-increase slope. Sulc and curvature use two-sided tests with no predicted direction. The key estimate is PC2 Δ in the lowest-CSF-increase quintile: if its 95% CI excludes zero, report that the outer-direction effect remains where partial-volume change is smallest; if it includes zero, report that the evidence is concentrated where CSF increase is clearer. This is a spatial association, not a causal test or a direct separation of tissue and partial-volume effects. Compare descriptively with V2 simulation.

### A10: cytoarchitectonic stratification and clustering (registered, execution deferred)

When separately authorized to resume A10 after A8, sample group-template maps to the same ico4 nodes: von Economo–Koskinas cortical types (7 categories); Mesulam hierarchy (4 levels, skip with README explanation if no reliable fsaverage map); BigBrainWarp BigBrain microstructural profile covariance gradient G1; optionally group-template T1w/T2w intracortical myelin. Do not use participant maps. For each categorical class report mean A8 Δ and bootstrap CI using A8 replicates; spin categorical labels for between-class null distributions. For continuous maps report Spearman correlation, A8 bootstrap CI and spin p. Report estimates, CI and spin p without a multiple-testing family or causal claim.

After atlas analysis, cluster each node's three-PC Δ vector by k-means for k=2–6, select k by silhouette coefficient and report adjusted Rand index against categorical A10 maps. Clustering is descriptive and receives no inferential test. The README must state that 1 mm DWI cannot resolve cortical layers and that relative depth does not map to cell layers identically across cortical types and folds; findings may be described as associations with cytoarchitecture only.

Priority is A8 bootstrap and its required outputs first, then A9 using those replicates. A10 and the proposed IPBN section are not to be run now. IPBN requires separate preregistration and instruction after article section 6 is settled.
