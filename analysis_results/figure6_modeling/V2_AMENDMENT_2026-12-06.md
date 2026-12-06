# V2 amendment (2026-12-06; before any V2 forward simulation)

Fixed by the user before any V2 simulated age effect has been computed or viewed. At commit time the only V2
outputs are the sampled-fraction support audit (`5354873`) and its algebraic checks; the T1-grid / blur /
DWI-resampling null tests have not been run. Rules in `PREREGISTRATION.md` task 5.1,
`V2_IMPLEMENTATION_RECORD_2026-12-05.md` and `V2_FWHM_AMENDMENT_2026-12-05.md` remain in force except where this
record adds to them. A separate V2 instruction note circulated on 2026-12-06 is withdrawn and is not a source of rules.

## 1. Blur (adds a sensitivity analysis)

- **Primary (unchanged):** the calibrated blur is applied to synthetic MD, as in the FWHM amendment.
- **New sensitivity:** blur applied to the signal S_b/S_0, then MD_sim = −ln(S_b/S_0)/b. Same calibrated kernel,
  same sampling and models. Run only for the primary combination (version A, effective FWHM 2.12 mm, primary D_CSF).

## 2. Outcome measures (adds one outcome)

- **Primary (unchanged):** as preregistered — in older CN, PC1, PC2, PC3 mean T by age band, and the age slope of the
  projection residual ‖x − PPᵀx‖², each with the observed values side by side; R9 + corrected A1 depth contrasts
  (original bands 20–35% / 65–80% and shifted bands 25–40% / 60–75%), models A and B, whole cortex and DK 34 regions.
- **New additional outcome:** the A8 model (all CN, age spline + sex + local thickness; Δ from age 55 to 75) for PC1,
  PC2, PC3 in T-equivalent units, computed identically on simulated and observed data. T-equivalent standardization of
  simulated data uses the observed young-reference mean and SD (not re-estimated from simulated data).

## 3. Interpretation (confirms the preregistered rule)

The preregistered rule stays the only decision rule: CI of β_obs overlapping CI of β_sim → "consistent with the
magnitude explainable by partial volume"; β_obs clearly larger → "exceeds what partial volume alone can explain".
β_obs/β_sim with bootstrap CI is reported descriptively. No ratio-band classification is used.

## 4. Tissue diffusivities

Fixed for all subjects and ages, as preregistered: D_GM = exp(mean young-CN whole-cortex log MD at depths 8–12);
D_WM = median young-CN white-matter MD. D_CSF is reported in both preregistered versions. **Primary D_CSF = median
young-CN ventricular MD**; 3.0 × 10⁻³ mm²/s is the second version. The numeric values, the white-matter and
ventricle masks used, and their source files are recorded in `run_metadata.json` before the null tests are run.

## 5. Node set

All V2 analyses use the preregistered 4,517-node mask (`outputs/depth_contrast_r9/node_mask.csv`: 4,687 ico4 nodes
minus the 170 thickness-incomplete nodes). Observed values are recomputed on this node set for every outcome that was
previously computed on 4,687 nodes (PC1–3 band T means, projection residual and the A8 Δ); the PCA-N basis itself is
unchanged. The 170 excluded nodes and their DK regions are listed in `outputs/v2_simulation/excluded_170_nodes.csv`.

## 6. Run grid

Primary: version A × 2.12 mm × primary D_CSF, blur on MD. Sensitivity: {A, B} × {2.12, 1.69 mm} × {two D_CSF}
(8 combinations, blur on MD) plus the signal-blur run (section 1). Null tests (record of 2026-12-05: GM = 1, and equal
diffusivities; |simulated age slope| < 1e-8) must pass in both A and B on the full pipeline before any combination
is run. Outputs: `outputs/v2_simulation/`, each run with `run_metadata.json` (git hash, inputs, kernel parameters,
measured FWHM, seed).
