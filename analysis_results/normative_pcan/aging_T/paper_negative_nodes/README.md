# Exploratory audit of negative A8 node deltas (2026-12-06)

This is a post hoc check of the A8 55-to-75-year T-equivalent delta, not a new pre-specified decision rule. The 193 CN and existing 2,000 stratified A8 bootstrap draws were reused. Node-level percentile 95% CIs and two-sided bootstrap tail probabilities were computed from the saved draws; Benjamini–Hochberg FDR was applied across all 4,687 × 3 node-by-PC tests. The minimum attainable two-sided bootstrap p is 2/2001. No existing A8 output was changed.

| Component | CI entirely below 0 | Negative with BH q < .05 | Connected pieces | Largest piece |
|---|---:|---:|---:|---:|
| PC1 | 0 | 0 | 0 | 0 |
| PC2 | 27 | 20 | 6 | 10 |
| PC3 | 13 | 6 | 6 | 4 |

Under an ideal all-null model, a one-sided negative 95% CI event would occur in about 2.5% × 4,687 = 117 nodes per PC. This is only a rough reference: the nodes are spatially dependent and A8 has widespread non-null positive effects. The FDR results are the multiplicity-adjusted nodewise description.

The two largest PC2 pieces are left isthmus cingulate (10 nodes, 8 with q < .05) and right posterior cingulate (9 nodes, 8 with q < .05). Thus the visible medial pattern has connected bilateral components, although the pieces are not one contiguous cross-hemisphere cluster.

Of the 27 PC2 negative-CI nodes, 21 are in the 170-node thickness-incomplete exclusion set; among the 20 PC2 negative FDR nodes, 16 are in it. On fsaverage4 white, their median geodesic distance to non-cortex (medial-wall) vertices is 9.60 mm, versus 65.87 mm among other nodes. Median distance to the nearest one of the 170 excluded nodes is 0 mm, versus 63.13 mm among other nodes. Median thickness is 1.60 versus 2.45 mm; median fraction of 193 CN with all 21 MD values valid is 97.93% versus 100%. Distances are on the fsaverage4 white surface, using its mesh edges. The six negative-CI nodes outside the 170-node exclusion set have median medial-wall distance 71.87 mm, excluded-node distance 58.29 mm, thickness 2.38 mm, and complete-profile coverage 100%.

R9 Model A (outer MD at 20–35% minus inner MD at 65–80%; age/10 + sex + local thickness, HC3) was fit to the raw MD contrast averaged within each negative PC2 piece. Units are 10⁻³ mm²/s per decade:

| Area | n CN | Slope | 95% CI |
|---|---:|---:|---:|
| All 27 PC2 negative-CI nodes | 193 | +0.0160 | +0.0081 to +0.0240 |
| Left isthmus cingulate, 10 nodes | 192 | +0.0146 | +0.0045 to +0.0247 |
| Right posterior cingulate, 9 nodes | 192 | +0.0196 | +0.0080 to +0.0312 |

The raw outer-minus-inner age association is positive in the two prominent medial pieces, so it does **not** reproduce the negative sign of their A8 PC2 T-equivalent delta. These measure different quantities; the comparison is a directional diagnostic, not an equivalence test. Smaller pieces are listed in `depth_contrast_model_A.csv`.

N2's stratified random split (seed 20261206) produced disjoint groups of 97 and 96 CN. All 27 full-sample PC2 negative-CI nodes had negative A8 point estimates in both split fits; see `../n2_split_half/README.md`. Since the 27 targets were selected using the full sample, this is a selected-set sign-stability check, not independent replication.

Files: `summary.csv`, `node_flags.csv`, `clusters.csv`, `node_location_support.csv`, `location_support_summary.csv`, `depth_contrast_model_A.csv`, and scripts in this directory. The original 170-node list is `analysis_results/figure6_modeling/outputs/v2_simulation/excluded_170_nodes.csv`.

## Update after A8 amendment 3 (2026-12-06)
Rerun with the minimum-young-support rule (`A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md`): node cells of draws with
< 4 distinct usable young participants are missing; CIs and tail p use the remaining draws per node. The tables
above describe the earlier run. The current files give:

| Component | CI entirely below 0 | Negative with BH q < .05 | Connected pieces | Largest piece |
|---|---:|---:|---:|---:|
| PC1 | 0 | 0 | 0 | 0 |
| PC2 | 26 | 20 | 6 | 10 |
| PC3 | 13 | 6 | 6 | 4 |

Node 3575 (rh posterior cingulate, excluded set, 846 of 2,000 draws kept) no longer has a CI entirely below 0, so
the former 2-node rh posterior cingulate piece is now the single node 3577. Of the 26 nodes, 20 are in the 170-node
exclusion set (16 of the 20 FDR nodes). The six outside it are unchanged. All-node depth contrast (model A, 26 nodes):
+0.0162 [+0.0082, +0.0241]. The two large pieces and their depth-contrast slopes are unchanged. The N2 sign check
covered the earlier 27 nodes, which include all 26.
