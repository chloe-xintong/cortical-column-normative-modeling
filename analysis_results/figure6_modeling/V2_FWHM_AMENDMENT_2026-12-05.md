# V2 FWHM amendment (2026-12-05)

This amendment is fixed before the matched-FWHM V2 forward simulation is run.
The V2 partial-volume forward simulation specified in `PREREGISTRATION.md`
has not produced a matched-FWHM result at the time of this amendment. Existing
`outputs/smoothing_bias_v2` files concern a different smoothing-bias analysis;
they are not V2 partial-volume forward-simulation results. Figure 4's
acquisition-sampling null at 2.12 mm has already been generated and inspected,
and is disclosed here because it motivated the empirical FWHM choice.

The primary blur applied to synthetic MD uses the measured tensor-residual,
gray-matter-ribbon AFNI ACF effective FWHM of **2.12 mm** (median of 30 fixed
subjects; `analysis_results/figure4/audits/psf_basis/matched_fwhm.json`). The
**1.69 mm** b0-difference estimate is the prespecified sensitivity analysis.
Earlier resolution assumptions remain supplementary and cannot replace these
two estimates. All remaining V2 tissue parameters, subject geometry, model A/B,
cohort, bands, bootstrap, and decision rules remain as registered.

At commit time, no 2.12-mm or 1.69-mm V2 partial-volume simulation result has
been generated or viewed. This statement refers to V2 as defined in section
5.1, not to the separate Figure 4 null.
