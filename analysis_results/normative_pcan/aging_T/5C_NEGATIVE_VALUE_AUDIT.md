# 5C negative node values: calculation check

The plotted values come directly from `a8_node_delta_point.csv`, produced by `run_a8_point.py`. For each ico4 node and PC, the script fits the A8 Z2 model to the log-MD PC score in 193 CN participants, predicts the score at ages 55 and 75 with sex fixed at 0.5 and local thickness fixed at the CN mean, and calculates

`Δ_T_equivalent = (predicted_score_75 − predicted_score_55) / SD_young_PC_score`.

The denominator is a nonnegative young-CN sample SD (37 participants), so a negative Δ is a negative fitted 75-minus-55 score change, not a sign introduced by standardization. PC2 was explicitly flipped before the fit so that positive means higher MD in the outer than inner cortex. PC1 and PC3 retain the aligned A8 basis orientation. No absolute value or one-sided clipping is applied in 5C; the diverging palette shows the negative tail.

Direct inspection of the saved point table gives 82/4,687 negative PC1 nodes, 448/4,687 negative PC2 nodes, and 433/4,687 negative PC3 nodes. Ranges are PC1 −0.251 to 1.180, PC2 −0.551 to 1.202, and PC3 −0.269 to 0.906 T-equivalent units. These are point-estimate counts only. The post-hoc negative-node audit using 2,000 stratified A8 bootstrap draws found 0, 27 and 13 nodes respectively whose 95% percentile CI lies entirely below zero; 0, 20 and 6 respectively also met BH q < 0.05 across 4,687 × 3 node tests. Those audit results are separate from the 5C point-estimate display.

The largest negative-CI PC2 pieces are near the left isthmus cingulate and right posterior cingulate. Most negative-CI PC2 nodes overlap the 170-node V2 thickness-incomplete exclusion set or lie near the medial wall; see `paper_negative_nodes/README.md`. Negative 5C colors therefore must not be described as node-level significant tissue effects. The requested thin black cluster outlines are deferred until the C-part check is declared complete.

## Update (2026-12-06): C-part check closed, outlines added
- Bootstrap robustness: 70 of the 2,000 saved A8 draws contain a node-PC cell with |Δ T-eq| > 20 (ill-conditioned fits
  at nodes 3537, 3575, 456; see `AGE_SCALE_2026-12-06.md`). Recomputing the node CIs with those cells set to missing
  gives the same negative-CI sets (PC2 27 nodes, PC3 13 nodes, identical membership). Of the negative-CI nodes, only
  node 3575 (PC2) has such cells (43 draws).
- Outlines in 5C (`build_5c_maps.py`, `MIN_PIECE = 3`): connected pieces of ≥ 3 negative-CI nodes from
  `paper_negative_nodes/clusters.csv`; the outline is the boundary of the one-ring patch around the piece's nodes,
  drawn where the patch faces the camera. Threshold chosen post hoc. Caption: `FigS_A8_5C_node_maps.caption.md`.
- Render with an environment that has nilearn (e.g. `/home/apps/ubuntu-22.04/anaconda3/bin/python`).
- After A8 amendment 3 (support rule) the negative-CI sets are PC2 26 (node 3575 dropped) and PC3 13. The outlined
  pieces (≥ 3 nodes) are unchanged.
