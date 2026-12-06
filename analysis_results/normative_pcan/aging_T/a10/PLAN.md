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
