# Figure 4B matched-FWHM amendment: pre-specified decision rules

Written 2026-12-03, before the AFNI smoothness estimates for the sample were
aggregated (only one subject, D0050, was run as a pipeline smoke test) and
before any FWHM > 0 null was run on the formal ico5 K15, 325-subject pipeline.

## 1. Estimate the actual smoothness

- Sample: the 30 subjects fixed by seed 20261125
  (`audits/psf_basis/empirical_fwhm_selected_subjects.csv`), already drawn for
  the earlier Python ACF audit.
- Noise maps: (primary) the residuals from refitting the DWI tensor with
  `dwi2tensor -predicted_signal`, using all 27 volumes;
  (secondary) `(b0_1 - b0_2)/sqrt(2)` from the two b=0 volumes.
- Mask: (primary) the rasterized O3 cortical ribbon within the brain mask;
  (secondary) the whole brain mask.
- Tool: `3dFWHMx -ShowMeClassicFWHM -acf`. The quantity used is the effective
  FWHM of the mixed ACF `a*exp(-r^2/2b^2)+(1-a)*exp(-r/c)`.
- Matched FWHM = the median of the primary effective FWHM across subjects,
  rounded to 0.01 mm.

## 2. Rerun the null

- The acquisition-sampling null is unchanged (same pairs, seeds, recoloring, and
  aggregation). Its Gaussian PSF FWHM is set to the matched value (primary
  analysis). The sensitivity grid is 0, 1, 1.5, 2, 2.5, 3, 4, 5, 6 mm.
  The grid extends past 2.5 mm because the 20-subject pilot still showed a
  positive excess at 3 mm.
- All conditions use 325 subjects and 100 realizations each, and are paired on
  seeds.

## 3. Decision rule (fixed now)

- Endpoint: the nearest distance bin, (0, 2] mm. Per subject, take
  `E_real - E_null` (local-excess similarity relative to the 20-30 mm
  reference, with the median taken over realizations). Then take the
  across-subject median with a 10,000-replicate percentile bootstrap 95% CI
  (seed 20261020).
- If the matched-FWHM CI lower bound is > 0, the original conclusion is
  retained.
- If the CI lower bound is <= 0, the conclusion is rewritten as: "local profile
  similarity is consistent with the degree explainable by acquisition
  smoothing".
- Tipping point: the smallest FWHM at which the (0, 2] mm CI lower bound is
  <= 0. It is found by linear interpolation of the lower bound between grid
  points. If no grid point reaches it, it is reported as "> 6 mm".
- The 0-10 mm local-excess AUC is reported as a secondary endpoint and does
  not drive the decision.
- Caveat to report: the null uses a Gaussian kernel, while the empirical ACF
  has a heavier exponential tail. The effective FWHM is therefore a summary
  match, not an exact one.
