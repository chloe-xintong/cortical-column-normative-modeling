# R7-B pre-run cohort audit

R7-B is fixed in the NM-PCA preregistration at commit `6777b20`. Clinical computation awaits the requested STOP B confirmation.

The copied, previously generated R7 audit gives G: 156 older CN, 15 MCI, 6 AD (177 total); C adds 21 Other/Impaired and 19 Unknown (217 total). `prerun_cohort_steps.csv` gives each exclusion and remaining count. D0343 was excluded at the invalid-sex-code step; D0271/D0285 at the source-image QC step. Because R7-B retains the original R7 cohort definition, this is the required pre-run table; the new Z2 implementation must verify exact participant IDs before clinical analysis.
