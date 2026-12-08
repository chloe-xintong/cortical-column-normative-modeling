# A10 frozen analysis plan (2026-12-06; before atlas–outcome computation)

## Status and atlas inputs

Step 1 mapping and QC passed after two user-specified corrections, both made before A10 outcome variables were accessed. The map is fixed in `atlas_nodes.csv` and `atlas_dk68.csv`; source versions, MD5, spatial methods and spot checks are in `mapping_qc.md` and `source/SOURCE_MANIFEST.csv`. The original five von Economo–Koskinas structural classes are used. Mesulam DK assignment uses the complete fsaverage vertex majority; a top-two share gap <5 percentage points yields `mixed`, excluded only from DK-level Mesulam categorical tests. `lh_transversetemporal` is mixed. Node-level labels are unaffected. Layer-IV share is IV/sum(I–VI), not a layer-specific MRI measurement.

The suggestion that paralimbic or agranular cortex might age more strongly arose after viewing regional results. It is **exploratory, not a prospective directional hypothesis**. All atlas–outcome analyses describe spatial correspondence and make no causal or literal cortical-layer claims.

## Step 2: young-CN baseline validation

Use the same 37 young CN participants and 4,687 ico4 nodes as A8. Outcome maps, computed without fitting a normative age model:

1. Mean raw-MD depth contrast at each node: outer depths 20–35% (indices 4–7) minus inner depths 65–80% (indices 13–16), in 10⁻³ mm²/s.
2. Gradient shape score: each participant's 21-depth raw-MD profile is mean-centered within profile, then projected on the **frozen original Figure 3 spatial PCA PC1 loading** after applying the original PCA feature-centering vector.
3. Boundaries-minus-middle shape score: the same projection on the frozen original Figure 3 spatial PCA PC2 loading. The Figure 3 PCA basis is not refitted; source is the final coverage95 `tables/figure3B_pca_loadings.csv`. The sign follows those saved loadings.

Take the subject mean at each node using available complete profiles. For each DK region, average the node outcomes within the hemisphere; then give DK regions equal weight in class summaries. Report per-class means with 95% percentile CIs from 2,000 subject bootstrap draws (37 resampled participants per draw, seed 20261206). This bootstrap concerns participant uncertainty and does not make the single BigBrain atlas a population sample.

## Step 3: exploratory aging

Outcome maps: A8 PC1 T-equivalent Δ(55→75), R9 depth-contrast age slope for model A and model B (B primary), and A8 PC2/PC3 Δ for reference only. PC2/PC3 interpretation must note partial-volume sensitivity. Use the saved A8 2,000 subject bootstrap draws for A8 class means. Before the A8 outlier diagnostic is complete, set a draw's node value with |Δ| >20 to missing in that draw only, and record counts. For R9, use existing paired subject bootstrap draws if available; otherwise generate 2,000 subject draws with the R9 models and record seed and indices before inference. Do not substitute whole-cortex uncertainty for node/region uncertainty.

## Tests, spins and CIs

At both ico4-node and 68-DK levels, for each of the eight outcome maps across Steps 2–3:

- ENIGMA five-type and Mesulam four-level maps: class means and subject-bootstrap 95% CIs. One **omnibus** spatial spin test per map × level × outcome; no class-by-class pairwise tests. The statistic is the weighted between-class mean-square contrast. Rotate categorical labels within hemisphere, reassigning by nearest registered sphere coordinate. For a nondirectional two-sided test, compare the absolute deviation of the observed statistic from the median of its spin null with the corresponding absolute deviations of null statistics.
- BigBrain layer-IV share: Spearman ρ and a spatial spin test. Also report a partial Spearman association after jointly regressing local thickness and template sulc from rank-transformed outcome and layer-IV maps with intercept, then correlate residuals and spin the residualized layer-IV map. The same finite-node/region mask is used for observed and null statistics. For both correlations, use two-sided |ρ| spin p. Node-level and DK-level results are separate tests.

Use 1,000 random sphere rotations, seed 20261209, with the right hemisphere mirrored as in A9. At the DK level use full-fsaverage DK-region sphere centroids and nearest-centroid label reassignment, preserving hemisphere; the mixed Mesulam region is omitted from categorical DK tests. Source-map labels or residual maps are rotated, never the outcome. Record effective unique spins and finite sample counts. Spin p = (1 + null statistics at least as extreme as observed)/(1 + 1,000). Class/level bootstrap CIs use the same subject draws for all comparisons. No causal interpretation or layer-resolved MRI claim is permitted.

## Single BH-FDR family and test inventory

The family contains **64 planned omnibus/association tests**: eight outcomes (three baseline, five aging) × two levels (node, DK) × eight map/test specifications (ENIGMA omnibus; Mesulam omnibus; IV simple Spearman; IV thickness+sulc partial Spearman, each at node and DK). Equivalently, each outcome contributes 2 × 2 categorical + 2 × 2 IV = 8 tests. BH-FDR is applied jointly to all 64 raw spin p values after Step 3. Both p_spin and q_BH_64 are reported. Step-2-only outputs may show q as pending until the complete family exists; no interim Step-2 FDR claim will be made. If a planned test is impossible because of data/mapping failure, stop and document a plan amendment before changing the family; do not silently drop it.

## Outputs and gates

After this plan and Step-1 files are committed, write `baseline_results.csv` (class estimates/CIs and test rows; p_spin with q pending), `aging_results.csv` after Step 3, then joint q values. Produce `FigS_A10_maps`, `FigS_A10_baseline`, and `FigS_A10_aging` under `a10/` with the repository paper figure style. Step 5 BigBrain straight-column boundary conversion remains optional and must follow Steps 2–4. All new outputs stay in `a10/`; existing A8/R9/V2 outputs are read-only.

## Amendment 2 — thickness, internal-depth and partial-volume sensitivity (2026-12-06; post hoc)

This section was appended **after the Step-2 young-CN baseline results and figure had been viewed**, and before running Step 3. The frozen text and its 64-test BH family above remain unchanged. The motivation is that granular/idiotypic sensory cortex tends to be thin; superficial MD can therefore be increased by CSF partial-volume mixing, producing an outer-minus-inner pattern even without a tissue-specific laminar effect. The following are **post-hoc sensitivity analyses**, not a new prospective hypothesis, and do not enter the original 64-test family. All tests remain nondirectional, use the same fixed atlases and 1,000 sphere rotations as the primary analysis, and are reported separately.

- **S1, thickness residualization:** For every Step-2 and Step-3 outcome map, regress its node values linearly on the mean local cortical thickness of the same participants used for that outcome (37 young CN for Step 2; 193 CN for Step 3), with an intercept. At DK level, first average both outcome and thickness within DK, then residualize across DK regions. Re-run all eight atlas specifications per outcome using residual maps. This includes the depth contrast and the PC-shape/aging reference maps; it is a map-level linear sensitivity, not a refit of the original normative model. In the IV partial-correlation specification, template sulc remains a joint covariate; avoid adding thickness a second time after residualization.
- **S2, internal depth bands:** For outcomes defined as a depth contrast only (Step-2 young contrast and Step-3 R9 model-A and model-B contrast slopes), use outer 20–40% (indices 4–8) minus inner 60–80% (indices 12–16), with the corresponding R9 model covariates unchanged. Re-run all eight atlas specifications for these three outcomes. The five PC-score/Δ outcomes are *not applicable* to a band-only contrast; no unchanged duplicate tests will be counted.
- **S3, observed minus simulated expectation:** Use the **already saved** V2 primary-condition simulated participant node×depth profiles and the existing post-hoc node maps on their paired 4,517-node mask. No forward simulation is rerun. Compute the eight Step-2/Step-3 outcome maps under the same definitions for observed and simulated data, then analyze observed minus simulated point maps. For A8 PC1–3 and R9 model-A, cross-check against `posthoc/b_node_maps.csv`; derive baseline maps and R9 model-B from the saved simulated profiles, not from whole-cortex summaries. Use the same observed young reference and fixed Figure 3 basis where relevant. Re-run all eight atlas specifications for each of the eight outcome maps. Report the excluded 170 nodes and any further paired missing values. If a required simulated node map cannot be reconstructed from saved outputs, mark that test unavailable and stop for an amendment before changing this family; do not launch a new simulation.
- **S4, DK leave-one-out:** For the DK-level layer-IV Spearman association for each of the eight outcomes (simple and thickness+sulc partial), drop one DK region at a time. Report the full ρ range, the region whose omission changes |ρ| most from the full estimate, and the ρ after that omission. This is descriptive stability analysis; its 68 leave-one-out values per outcome are not additional spin tests. The prior amendment-1 leave-one-out for the baseline depth contrast is retained as a separate earlier post-hoc result.

For S1–S3, class means and participant-bootstrap 95% CIs use the same subject resampling as the corresponding main outcome. The sensitivity spin tests form **one separate planned BH family of 152 tests**: S1 eight outcomes × eight atlas/level specifications = 64; S2 three contrast outcomes × eight = 24; S3 eight outcomes × eight = 64. Report raw spin p and `q_BH_sensitivity152`. S4 is descriptive and does not enter that BH family. Record the source/mask and number of valid spatial units for each test. Keep the post-hoc status visible in every sensitivity table and figure caption. The original primary estimates, spin p and `q_BH_64` are not replaced.

Presentation update to `FigS_A10_baseline`: put the hemisphere/level legend outside the data; order von Economo classes agranular → frontal → parietal → polar → granular and Mesulam levels idiotypic → unimodal → heteromodal → paralimbic. State that bars are percentile 95% CIs from 2,000 resamples of the 37 young CN participants. Note that `lh_transversetemporal` is mixed by the pre-outcome DK rule, reducing the DK idiotypic class by one region while leaving node-level labels intact.

## Amendment 3 — 10,000-rotation rerun for tests at the permutation floor (2026-12-06; post hoc)

(Requested as "修订 2". The number 3 avoids clashing with Amendment 2 above and with `AMENDMENT_1_PAIRWISE_LOO_2026-12-06.md`.)

- **When found:** after the Step-3 results (`aging_results.csv`, joint `q_BH_64`) and the Amendment-2 sensitivity results (`sensitivity_results.csv`) had been produced and inspected.
- **Finding:** all spin tests used 1,000 rotations, so the smallest attainable p is 1/1,001 = 0.000999. Three tests sit exactly at that floor: 1 of the 64 primary tests and 2 of the 152 sensitivity tests.
- **Reason:** the floor makes the smallest attainable BH q = m / (1,001 × k), where k is the number of tests at the floor. In the primary family (m = 64, k = 1) this is 0.064, and in the sensitivity family (m = 152, k = 2) 0.076. With 1,000 rotations no test in either family can reach q < 0.05. This is a limit of the permutation resolution, not of the data.
- **Procedure:**
  - Every test with raw spin p < 0.01 in either family is re-run with 10,000 rotations.
  - Seeds are fixed: rotation i uses `default_rng(20261209 + i)`, i = 0…9,999, so the first 1,000 rotations are the original ones.
  - Statistics, masks, label reassignment and the two-sided rule are unchanged. The re-run must reproduce the original 1,000-rotation p exactly when restricted to rotations 0…999.
  - q is recomputed by BH within each original family, with the 10,000-rotation p substituted for the re-run tests and the 1,000-rotation p kept for the others.
- **Reporting:** the 10,000-rotation p and q are reported **alongside** the preregistered 1,000-rotation p and `q_BH_64` / `q_BH_sensitivity152`. The original columns and files are not overwritten; new results go to `amendment3_spin10k.csv`.
- **Use of the 10,000-rotation results (added before any 10,000-rotation result was viewed):**
  1. q: re-run tests (4 primary, 10 sensitivity) use the 10,000-rotation p; all other tests keep their 1,000-rotation p (all ≥ 0.01, where 1,000 rotations give enough resolution). BH is then recomputed over the complete family (64 primary / 152 sensitivity).
  2. Conclusion hierarchy: the prespecified conclusions rest on the 1,000-rotation p and `q_BH_64` / `q_BH_sensitivity152`. The 10,000-rotation results are labelled a post hoc, higher-resolution permutation check and reported alongside, without replacing the original results. If a test reaches q < 0.05 only there, it is written as "reached q < 0.05 under a higher-resolution permutation test" and is not promoted to a primary conclusion.
- **Result (run after 66e41cd; `scripts/run_amendment3.py`, tables in `AMENDMENT_3_RESULTS.md`):** for every re-run test, rotations 0–999 reproduced the original p and estimate (asserted).
  - Primary family: Step-2 young depth contrast, Mesulam omnibus, reaches q < 0.05 under the higher-resolution permutation test at node level (p 0.0002, q 0.0096) and DK level (p 0.0003, q 0.0096).
  - The other two re-run primary tests stay above 0.05: Step-2 DK Fig 3 gradient × Mesulam q 0.051; Step-3 DK PC2 Δ × layer-IV partial ρ q 0.094.
  - Sensitivity family: 4 tests reach q < 0.05 under the higher-resolution test (S2 node and DK depth contrast × Mesulam, q 0.0076 and 0.011; S3 node and DK Fig 3 boundaries-minus-middle × Mesulam, q 0.0076 and 0.011).
  - Prespecified 1,000-rotation results are unchanged: no test has q < 0.05 in either family.

## Amendment 4 — conventional per-atlas BH correction (2026-12-08; post hoc, supplementary)

- **When added:** after the Step-2, Step-3 and Amendment-3 results had been viewed.
- **Reason:** for comparability with earlier work, which usually corrects within a single atlas (e.g. Paquola et al., 2019, eLife). This is a supplementary correction. It does **not** replace the prespecified `q_BH_64`; the prespecified conclusions still rest on `q_BH_64` with 1,000-rotation p (Amendment 3, point 2).
- **Families (primary):** each atlas (von Economo omnibus; Mesulam omnibus; layer-IV share = simple and partial Spearman) × each step (Step 2 young baseline; Step 3 ageing) is one family, 6 families in total. A family contains both levels (node, DK) and all outcomes of that step. Sizes: Step 2 — von Economo 6, Mesulam 6, layer IV 12; Step 3 — 10, 10, 20 (sum 64). BH is applied within each family separately.
- **p used:** as in Amendment 3: tests re-run with 10,000 rotations use the 10,000-rotation p; all others keep their 1,000-rotation p.
- **Sensitivity (S1–S3):** a separate set with the same definition, atlas × step, kept apart from the primary analysis. Each sensitivity analysis (S1, S2, S3) forms its own families, so 3 atlases × 2 steps × 3 analyses. S2 has one baseline and two ageing outcomes, so its families are smaller. Families are never pooled across S1–S3 or with the primary analysis.
- **Output:** `amendment4_per_atlas_q.csv`, one row per test: estimate, p used, `q_BH_64` (or `q_BH_sensitivity152`), `q_per_atlas`, family id and family size.
