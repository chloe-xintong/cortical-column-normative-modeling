# V2 implementation record (2026-12-05)

The user resolved two implementation points without changing preregistered
thresholds or decisions.

1. The no-partial-volume test sets GM = 1 and WM = CSF = 0 in tissue support.
   This makes the signal exactly exp(-800 × D_GM), hence MD_sim constant.
   Complementary test: retain the actual three FAST fractions, but set all
   three tissue diffusivities equal. Both resulting age slopes must have
   absolute value below 1e-8 before formal V2 runs. The second test also
   checks the geometry and resampling path.
2. DICOM is unavailable. Acquisition and stored matrix fields in JSON agree,
   while ReconMatrixPE = 512 conflicts with them. Native reconstruction mode
   remains unknown. The primary V2 uses the measured effective FWHM 2.12 mm,
   with 1.69 mm as sensitivity. Assumed native 1 mm and 328→512 interpolation
   belong only to supplementary analysis; their uncertainty does not block the
   main run.
3. The measured FWHM includes pipeline resampling. Before formal simulation,
   pass white noise through the same resampling and candidate Gaussian blur,
   measure effective FWHM with the same AFNI `3dFWHMx -acf` procedure, and
   calibrate the *added kernel* until total effective FWHM is 2.12 mm or
   1.69 mm. Record the calibrated kernel width for each condition. No extra
   2.12-mm kernel is added blindly.

Shared PVE sampling first resamples the unmasked FAST T1 PVE maps into the
DWI reference using the stored bbregister transform, then replays the O3
column coordinates with linear interpolation. T1 extraction edges can have
partial probability support; the real PVE maps are not renormalized there.
The GM=1 normalization is for the first null test only.

## Cohort correction

The first PVE sampling submission (`377620`) mistakenly used all 325 valid
imaging subjects, rather than the 193-CN main-analysis cohort. It was canceled
after provisional subject output directories had been created. On the user's
instruction, all 144 provisional subject directories and all 144 logs from
the canceled job were deleted. No V2 or A9 result was computed from them.
The corrected frozen roster is
`analysis_results/csf_pve/primary_cn193_manifest.csv`, in the exact V4-Z cohort
order: 37 young CN and 156 older CN. All 193 IDs are in the 325-person source
manifest and pass its coverage and valid-imaging flags. The corrected sampling
array is job `377765`, with output isolated under
`analysis_results/csf_pve/outputs/depth_pve/primary_cn193/` and per-subject
cohort-order metadata. Subsequent V2, V2b, and A9 main analyses must assert
this 193-person roster before fitting.

Sampling smoke test D0007 found 1,055 left and 835 right valid-geometry
node-depth samples with tissue-fraction sum below 0.95, out of about 3.15
million per hemisphere. In the equal-diffusivity null, these structural
edge samples would yield MD = D - log(sum fractions)/800 if treated as tissue.
Therefore the null's valid-tissue support must be defined explicitly before
testing β; these samples cannot be silently interpreted as tissue or silently
renormalized in the primary simulation. The formal simulation is held until
the two null tests pass on the prespecified analysis support.

## V2 tissue-support amendment (2026-12-06; before formal simulation)

The primary analysis uses the frozen 193-CN roster and sampled FAST fractions
in CSF, GM, WM order. Before constructing a simulated age effect, report the
distribution of S = f_CSF + f_GM + f_WM by each of 21 depths and by young/older
CN group: median S and fraction with S < 0.5. A sample with nonfinite fractions
or S < 0.5 is missing in both versions; record its exclusion fraction overall,
by depth, and by age group. The threshold is fixed at 0.5. Both versions use
the same valid-sample mask. Saved input fractions remain unchanged.

At each retained sample, with b = 800 and fixed age-invariant tissue
diffusivities, construct two signal versions:

* **A, primary (measured-fraction normalization):**
  S_b/S_0 = sum_t f_t exp(-b D_t) / S.
* **B, all unobserved fraction assigned to CSF (conservative scenario):**
  S_b/S_0 = sum_t f_t exp(-b D_t) + (1-S) exp(-b D_CSF).

For B, a fraction sum above 1 by at most 0.01 is attributed to interpolation
roundoff and divided by S before CSF completion; count and report these
samples. S > 1.01 is an assertion failure and stops the simulation. In A,
division by S applies to every retained sample. Convert each signal to
MD_sim = -log(S_b/S_0)/b. Both versions use the same acquisition/FWHM
calibration and downstream sampling and modeling paths.

Before running the age-effect simulation, run two nulls separately for A and B
on identical retained support: (a) GM = 1 and WM = CSF = 0; (b) retain actual
FAST fractions but set D_GM = D_WM = D_CSF. Both simulated age-slope absolute
values must be < 1e-8. A failure stops formal V2 and is not repaired after
looking at age-effect results. Null (a) uses unit GM fraction on retained
support, including in B, so no missing mass is introduced. Null (b) tests the
geometry and normalization/completion path.

After both nulls pass in both versions, run measured effective FWHM 2.12 mm
as primary and 1.69 mm as sensitivity, calibrating added blur as described
above. Report simulated/observed age-effect ratios and bootstrap CIs for PC1,
PC2, PC3, and depth contrasts. No rule above may be changed after viewing a
simulated-versus-observed age-effect comparison. B is a stronger CSF
completion assumption, not a mathematical upper bound on every regression
coefficient or signed contrast; its direction must be checked in the results.
