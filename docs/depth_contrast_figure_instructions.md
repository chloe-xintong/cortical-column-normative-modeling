# Depth-contrast figure: instructions for Claude Code (R9)

> Usage: copy this file into the repo `docs/` folder and tell Claude Code:
> "Read docs/depth_contrast_figure_instructions.md. Do step 0 first and commit it before computing anything. Stop at each STOP point and report as in section 5 of docs/figure6_modeling_instructions_for_claude_code.md."
>
> Do not touch Figure 4 files or jobs (another session owns them). Do not modify frozen outputs.

## Question (from advisor, 2026-12-02)

In Figure 6, MD showed a stronger association with age near the pial surface. Does the age association persist (1) when we stay away from the cortical boundaries, and (2) after accounting for average MD across the ribbon? And (3) how much does it depend on where the boundaries are placed?

---

## 1. Pre-specified design (commit as R9 in PREREGISTRATION.md before any computation)

### 1.1 Cohort
- **Primary:** all CN in the current Figure 6 model (M01u), **193 participants** = 37 young CN (28–49) + 156 older CN (50–78), from `cohort_table.csv` of task 0. This gives the widest age range.
- **Sensitivity (table only):** the 156 older CN (50–78), the age range of the Z layer and of Figure 7.
- The frozen 186-person Warped M2 cohort is not used (superseded).
- Use the same QC, coverage and MD processing as Figure 6 (Option 3 columns, 21 equidistant depth samples).
- Sex coding: 1 = male, 2 = female (verified). Age in decades (age / 10).
- All four model fits (2 models × 2 boundary conditions) and every region use **the same participants**. A participant missing any value needed by any fit is excluded from all fits, and the excluded participants are listed.

### 1.2 Depth convention and bands
- Columns are straight lines from the pial endpoint to the white endpoint (`03_column/build_template_columns.py`), sampled at fractions f = 0, 0.05, …, 1 (index k = 0…20; **0% = pial, 100% = white**). The spacing is equidistant, not equivolume.
- **Outer band:** 20–35% depth = indices 4, 5, 6, 7 (mean of the 4 samples).
- **Inner band:** 65–80% depth = indices 13, 14, 15, 16 (mean of the 4 samples).
- The two bands mirror each other around mid-depth and both stay at least 20% away from each boundary.
- **Depth contrast** C = mean MD(outer band) − mean MD(inner band), in raw MD units (×10⁻³ mm²/s). A positive age slope means MD rises faster with age in the outer band.
- **Ribbon-mean MD** R = mean of all 21 samples (0–100%).

### 1.3 Node mask and regions (fixed before results)
- Nodes: the 4,687 ico4 analysis nodes, minus the 170 without complete thickness in the 186 cohort, minus any node that fails the boundary-shift length check (1.4). The **same node mask** is used for both boundary conditions and both models.
- Regions: the **34 Desikan–Killiany cortical regions, combining both hemispheres** (each node's `template_label_name`), excluding unknown/medial wall. A region is analysed only if it has **≥ 5 valid nodes** after masking. The final list of regions and their node counts is written out and committed in step 1, before any outcome is computed.
- **Whole cortex:** all valid nodes. This is the **primary estimand**. The regional estimates are secondary.
- Aggregation: for each participant, compute C and R at every node, then average over nodes with equal node weight (ico4 nodes have approximately equal area). Thickness is the same node average of the local FreeSurfer thickness (`cortical_thickness` in the column files).

### 1.4 Boundary shift
- **Shift:** both boundaries move **0.25 mm toward the middle of the ribbon** (the pial boundary moves toward white matter, and the white boundary moves toward the pial surface). 0.25 mm is a quarter of the 1 mm voxel.
- In fractions: for participant i and node v, δ = 0.25 / L_iv, where L_iv is that participant's `column_length` at v. Each original fraction f maps to f′ = δ + f·(1 − 2δ). The bands (20–35%, 65–80%) and the ribbon mean are recomputed at the mapped fractions, so the band positions are now relative to the shifted boundaries.
- Length check: a node is dropped from the mask (for all analyses) if L_iv < 1.0 mm in any participant. The number of dropped nodes is reported.
- Thickness covariate: unchanged (original FreeSurfer thickness).
- Sampling at f′: **preferred** is exact resampling, i.e. build points pial·(1−f′) + white·f′, apply the existing T1→DWI transform, and sample MD trilinearly, exactly as in `04_profile_sampling/sample_template_columns.py`. **Fallback** (only if exact resampling is impractical; state which one was used): linear interpolation between the stored 21 samples along depth. Test for either route: at δ = 0 the code must reproduce the stored profiles (max relative difference < 1e-6).

### 1.5 Models (OLS, HC3 robust standard errors, 95% CI)
For the whole cortex and for each region separately:

- **Model A:** C ~ age_decade + sex + thickness
- **Model B:** C ~ age_decade + sex + thickness + R

Continuous covariates are mean-centred. Report β_age per decade with 95% CI. Fit both models under both boundary conditions (original, shifted), giving 4 fits per region.

### 1.6 Comparisons
- **Effect of adjusting for ribbon MD:** β_A − β_B, with a 95% CI from a participant bootstrap (10,000 resamples, fixed seed; refit both models in each resample).
- **Effect of the boundary shift:** Δβ = β_shifted − β_original for Model A and Model B separately, with the same participant bootstrap. Also report the change as a percentage of β_original.
- **Regional:** Benjamini–Hochberg FDR across regions within each model and boundary condition. The figure shows estimates and CIs. FDR is used only to mark regions, not to select them.
- **Interpretation (descriptive, fixed in advance):** the age association "persists after ribbon adjustment" if the whole-cortex Model B CI excludes 0 with the same sign as Model A. Boundary sensitivity is reported as Δβ and % change with CI; no pass/fail threshold.

### 1.7 Diagnostics to report (not used for decisions)
- Correlation between C and R, and the VIF of R in Model B (whole cortex and the regional range)
- Correlation between age and R
- Count of influential observations (Cook's distance > 4/n) for the whole-cortex fits; refit without them as a sensitivity line in the table only
- Number of nodes and participants per region

### 1.8 Sensitivity analyses (tables only, not in the figure)
1. Older CN only (n = 156, ages 50–78).
2. **Log-ratio contrast:** log(mean MD outer) − log(mean MD inner), with log ribbon-mean MD in Model B. This matches the log scale of the normative model (M01u) and removes any purely proportional scaling between the bands.
3. Age + age² in both models (whole cortex only), because the age effect on MD may accelerate after 60; report the linear term at the cohort mean age.

### 1.9 Relation to other tasks (decided before results)
- This analysis **replaces** the "outer − inner Z age slope" item of the Fig 6C bootstrap task (main instructions, section 8, task 1). The other items of that task are unchanged.
- The post hoc outer burden in main instructions task 3 uses **depths 4–7 (20–35%)**, the same outer band as here, instead of 3–6. If 3–6 was already computed, report both and label 3–6 as superseded.
- R7 sensitivity analysis 7 (drop depths 0–2) is unchanged.

---

## 2. Steps

**Step 0 — pre-registration.** Append sections 1.1–1.7 verbatim to `analysis_results/figure6_modeling/PREREGISTRATION.md` as **R9**, with a disclosure line: "Design proposed by the advisor after seeing Figure 6; bands, regions, shift size and models were fixed before any depth-contrast value was computed." Commit.

**Step 1 — masks and cohort (no outcomes yet).** Build the node mask and region list (including the length check), the participant list, and a cohort table. Commit. **STOP 1:** report node and region counts, dropped nodes, and the N per region.

**Step 2 — shifted sampling.** Implement exact resampling (or the fallback) with `--mode smoke` (5 participants, 2 regions) and the δ = 0 reproduction test. Then run in full via sbatch.

**Step 3 — models and bootstrap.** Compute C and R for both boundary conditions; fit Models A and B; run the bootstraps.

**Step 4 — figure and tables.**

**STOP 2:** report as in section 5 of the main instruction file, using the cloud command if it works; otherwise print the full report in the terminal.

Output folder: `analysis_results/figure6_modeling/outputs/depth_contrast_r9/` (with `run_metadata.json`, tests in `tests/`).

---

## 3. Figure layout (one figure)

- **A. Schematic.** One column from pial (0%) to white (100%) with the outer band (20–35%) and inner band (65–80%) shaded, the original boundaries (solid) and the boundaries shifted by 0.25 mm (dashed), and the contrast definition written out.
- **B. Whole cortex.** Forest plot of β_age per decade with 95% CI: Model A and Model B, each under the original and shifted boundaries (4 rows). Annotate β_A − β_B and the two Δβ (with bootstrap CI).
- **C. Regions.** Forest plot of the 34 bilateral DK regions grouped by lobe; Model A and Model B side by side for each region (original boundaries); FDR-significant estimates marked.
- **D. Boundary sensitivity.** β_shifted against β_original for each region, both models (different markers), identity line; inset text with the whole-cortex Δβ and % change.

Units: ×10⁻³ mm²/s per decade. Use the repository figure-style standard (`analysis_results/FIGURE_STYLE_STANDARD.md`).

## 4. Tables (CSV + README)

1. Whole cortex: N, β, SE, CI, p for all 4 fits; β_A − β_B; Δβ for A and B; diagnostics.
2. Regional: same columns per region, plus q (FDR) and number of nodes.
3. Cohort and mask table.
