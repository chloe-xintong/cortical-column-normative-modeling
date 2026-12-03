# R7-B pre-run cohort audit

R7-B is fixed in the NM-PCA preregistration at commit `6777b20`. The user confirmed the 193-CN reference and cohort on 2026-12-03, authorizing clinical computation.

The copied, previously generated R7 audit gives G: 156 older CN, 15 MCI, 6 AD (177 total); C adds 21 Other/Impaired and 19 Unknown (217 total). `prerun_cohort_steps.csv` gives each exclusion and remaining count. D0343 was excluded at the invalid-sex-code step; D0271/D0285 at the source-image QC step. `run_primary.py` verified exact CN reference IDs against this cohort before fitting.

`run_primary.py` generated five-fold age-stratified OOF PCA-N/Z2 scores for older CN, full-reference Z2 scores for the 61 non-CN participants, burden, the three primary OLS-HC3 tests, Holm correction, participant-bootstrap median differences, and positive PC2 burden. `run_followup.py` generated column burden, empirical-threshold sensitivity, cognition-adjustment sensitivities, the 98% coverage sensitivity, original R7 continuity rows, exploratory PC burdens, and Fig 7A example IDs. The full node-level scores are in `z2_pcan.npy` (local artifact; excluded by repository ignore rules).

**Status: incomplete clinical report.** The two Z2 control models, their paired bootstrap comparisons, projection-residual analysis, maps, protocol and eddy QC sensitivities remain to run. Existing results must not be presented as the complete R7-B analysis. The main family estimates currently in `primary_results.csv` are: MCI–CN +0.043 percentage points [−1.316, 1.401], AD–CN +2.347 [−1.528, 6.222], and cognition −0.302 [−0.630, 0.026] per burden SD. Holm-adjusted p values are 0.951, 0.470, 0.215. AD n=6 is descriptive per preregistration. No prespecified primary effect has a 95% CI excluding zero.

The five GCC component domains have now been analysed separately, with a diagnosis-adjusted sensitivity check. See `COGNITION_DOMAINS.md` and `cognition_domain_results.csv`.
