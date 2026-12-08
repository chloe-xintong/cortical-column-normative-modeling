# R7-B pre-run cohort audit

R7-B 的提交（`6777b20`，2026-12-03 17:19:54 EST）早于任何临床结果的生成；首个临床结果提交为 `9399189`（2026-12-03 17:43:51 EST）。

R7-B is fixed in the NM-PCA preregistration at commit `6777b20`. The user confirmed the 193-CN reference and cohort on 2026-12-03, authorizing clinical computation.

The copied, previously generated R7 audit gives G: 156 older CN, 15 MCI, 6 AD (177 total); C adds 21 Other/Impaired and 19 Unknown (217 total). `prerun_cohort_steps.csv` gives each exclusion and remaining count. D0343 was excluded at the invalid-sex-code step; D0271/D0285 at the source-image QC step. `run_primary.py` verified exact CN reference IDs against this cohort before fitting.

`run_primary.py` generated five-fold age-stratified OOF PCA-N/Z2 scores for older CN, full-reference Z2 scores for the 61 non-CN participants, burden, the three primary OLS-HC3 tests, Holm correction, participant-bootstrap median differences, and positive PC2 burden. `run_followup.py` generated column burden, empirical-threshold sensitivity, cognition-adjustment sensitivities, the 98% coverage sensitivity, original R7 continuity rows, exploratory PC burdens, and Fig 7A example IDs. The full node-level scores are in `z2_pcan.npy` (local artifact; excluded by repository ignore rules).

**Status: incomplete clinical report.** (Update 2026-12-08: the two Z2 control models and their paired bootstrap comparisons have now been run; see below.) Projection-residual analysis, maps, protocol and eddy QC sensitivities remain to run. Existing results must not be presented as the complete R7-B analysis. The main family estimates currently in `primary_results.csv` are: MCI–CN +0.043 percentage points [−1.316, 1.401], AD–CN +2.347 [−1.528, 6.222], and cognition −0.302 [−0.630, 0.026] per burden SD. Holm-adjusted p values are 0.951, 0.470, 0.215. AD n=6 is descriptive per preregistration. No prespecified primary effect has a 95% CI excluding zero.

The five GCC component domains have now been analysed separately, with a diagnosis-adjusted sensitivity check. See `COGNITION_DOMAINS.md` and `cognition_domain_results.csv`.

## Update 2026-12-08: cognition cohort, controls, per-component burden, aggregation scale

### Deviation from the preregistration: cognition in cohort G
By user decision (2026-12-08), the cognition test P2 uses cohort G (CN 156 + MCI 15 + AD 6, n = 177) as the main analysis instead of the preregistered cohort C (n = 217, which adds 21 Other/Impaired and 19 Unknown). The rule for choosing the Fig 6d examples (B9) is applied in G as well. Results are in `primary_results_cognitionG.csv`. P1a and P1b are unchanged. Holm correction covers the three tests.

| Analysis | n | β per SD burden [95% CI] |
|---|---:|---|
| P2 in G (main; Holm p = 0.39) | 177 | −0.327 [−0.749, 0.095] |
| P2 in C (preregistered) | 217 | −0.302 [−0.630, 0.026] |
| P2 in G + diagnosis | 177 | −0.170 [−0.373, 0.032] |
| P2 in older CN only | 156 | +0.013 [−0.085, 0.110] |

Cognition checks (`cognition_checks_G.csv`, `cognition_top5_cooks_G.csv`) cover the five participants with the largest Cook's distance: D0070, D0370, D0064 and D0083 (all AD) and D0241 (CN). Without them β = −0.045 [−0.179, 0.090]. Spearman ρ is −0.03 [−0.18, 0.13] in G and 0.05 [−0.10, 0.20] in older CN. The linear association therefore rests on a few AD participants with very low cognition. Cognitive domains in G are in `cognition_domain_results_G.csv` (`run_cognition_domains.py G`); the C version is unchanged.

### B6 control models (`run_controls.py`, outputs in `controls/`)
Both controls use the Z2 framework: the 193 all-age CN reference, a natural age spline, sex, age-varying variance, 5-fold OOF scoring for CN, and |Z| > 2 burden.
- DK region mean MD: the 68 DK regions, log MD averaged over each region's nodes and depths, with region mean thickness as a covariate (R7 §8) and no pooling.
- Node thickness: raw scale, no thickness covariate, 5 mm pooling.

PCA-N (Z2) adjusts for node thickness. Burdens are standardised in older CN. Paired bootstrap: 10,000 replicates resampled within diagnosis, seed 20261207. AUC AD vs CN is 0.71 for PCA-N, 0.92 for region MD and 0.92 for thickness. Column − control paired differences are −0.21 [−0.40, −0.04] (region MD) and −0.21 [−0.44, −0.02] (thickness).

### B8 per-component burden (`run_pc_burden_table.py`; `pc_burden_comparison*.csv`)
PC1, PC2 and PC3 burdens are reported beside the two controls (estimates and CI only). The AD signal is in PC1 (AD − CN 1.96 CN SD [−0.52, 4.45]; AUC 0.72 [0.43, 0.99]); PC2 and PC3 have AD − CN of about 0.4 CN SD.

### Post hoc: PC1 region mean (`run_pc1_region.py`; `pc1_region_auc.csv`) and S6-3 aggregation scale (`run_scale_auc.py`; `scale_auc.csv`)
**Post hoc, exploratory, not preregistered;** requested after the B6 and B8 results were seen. Only PC1 is used. A region's value is the mean of its nodes' PC1 Z. Scales run from ico4 node through Schaefer 400/200/100 (7 networks, fsaverage annot, label 0 excluded) and DK 68 to lobe (hemisphere × 6 lobes from `build_5d_forest.REGION_LOBE`) and whole cortex. Two measures per scale:
- (a) the mean of region-mean Z (continuous);
- (b) the fraction of regions with |Z| > 2 after re-standardising each region by the older-CN mean and SD.

AUC CI come from 10,000 replicates (seed 20261207). All scales are listed and none is selected. AD n = 6.

Results:
- (a) gives AD vs CN AUC 0.86–0.87 at every scale. At the node and whole-cortex scales it is the same quantity by construction (the mean over all valid nodes); the other scales differ only in how regions are weighted.
- (b) rises from 0.74 (node) to 0.87 (DK 68); lobe gives 0.78 and whole cortex 0.81. At the whole-cortex scale, (b) is a 0/1 indicator.
- The region MD and thickness controls give 0.92. All CI are wide; the lower bounds are about 0.47–0.72.
- MCI vs CN AUC is 0.43–0.58 at every scale.

The PC1 threshold burden is therefore weaker for AD than a continuous summary or a coarser-scale threshold. The gap to the region MD control is mainly due to the node-level threshold count, not the PC1 measure.

### Post hoc: does PC1 add to thickness? (`run_cognition_increment.py`; `cognition_increment.csv`)
**Post hoc, exploratory; requested 2026-12-08.** Predictors:
- Node thickness burden (B6 control).
- PC1 mean deviation: the mean of node PC1 Z over the whole cortex.

Both are standardised by the older-CN mean and SD. Models are OLS with age, sex and coverage, HC3. ΔR² is computed from one fixed 10-fold split (seed 20261208); its CI comes from 10,000 bootstrap replicates of the out-of-fold errors, without refitting. Estimates and CI only.

| Sample | Thickness alone β | Partial β thickness | Partial β PC1 | 10-fold CV R², thickness → + PC1 | ΔR² [95% CI] |
|---|---|---|---|---|---|
| Older CN (n = 156) | −0.122 [−0.209, −0.034] | −0.123 [−0.211, −0.035] | +0.021 [−0.062, 0.104] | 0.051 → 0.026 | −0.025 [−0.054, −0.002] |
| G (n = 177) | −0.372 [−0.677, −0.066] | −0.322 [−0.573, −0.071] | −0.191 [−0.434, 0.052] | 0.128 → 0.103 | −0.025 [−0.128, 0.017] |

The CV R² includes age, sex and coverage. Thickness burden is associated with cognition within CN. Adding PC1 mean deviation does not improve out-of-sample prediction; in CN it slightly reduces it.

AD vs CN in G (**descriptive only, AD n = 6**): logistic regression without covariates, leave-one-out probabilities, bootstrap within group without refitting.

| Model | LOO AUC [95% CI] |
|---|---|
| Thickness only | 0.855 [0.618, 0.988] |
| Thickness + PC1 | 0.824 [0.491, 1.000] |
| Δ AUC | −0.031 [−0.144, 0.038] |

### S6-4 minimum detectable effect (`run_mde.py`; `mde.csv`)
Computed post hoc at the achieved sample sizes. Settings:
- Power 0.80, two-sided; α = 0.05, and 0.05/3 for the most stringent Holm step.
- Group tests: two-sample t (noncentral t), with no covariates.
- Cognition: partial correlation with 3 covariates.

Results at α = 0.05:

| Test | n | Minimum detectable effect | Observed |
|---|---|---|---|
| MCI − CN | 15 vs 156 | d = 0.76 (≈ 1.7 pp; AUC 0.70) | 0.02 |
| AD − CN | 6 vs 156 | d = 1.17 (≈ 2.6 pp; AUC 0.80) | 1.07 |
| Cognition, G | 177 | partial r = 0.21 (β ≈ 0.22 per SD) | −0.33 |
| Cognition, older CN | 156 | partial r = 0.22 (β ≈ 0.13 per SD) | 0.01 |

The minimum detectable effects use the 0.80 power threshold. The observed AD − CN effect (1.07) is just below it. The observed cognition β in G (−0.33) exceeds it, yet its CI includes zero: a few AD participants with very low cognition inflate the HC3 standard error, so the normal, equal-variance assumption behind the calculation does not hold. The notebook places the increment analysis above as S6-5.
