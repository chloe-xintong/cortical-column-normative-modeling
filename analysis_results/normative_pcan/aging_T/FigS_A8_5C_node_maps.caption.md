# FigS_A8_5C_node_maps (per-PC colour scale) and FigS_A8_5C_node_maps_common_0p6 (shared ±0.6 scale)

Node-level change from 55 to 75 years in the A8 Z2 model, Δ55→75 (T equivalent), for PC1–PC3 on the fsaverage4
inflated surface (left/right, lateral/medial; same views, layout and rendering as Fig. 5D). Diverging colour scale
centred on 0; per-PC limits at the 98th percentile of |Δ| (first version) or ±0.6 for all three PCs (second version).
Flat grey (#EEEEEE): no data (medial wall). Colours are **node-level point estimates; no node-level inference is shown
by the colours.** Thin black outlines: connected pieces of ≥ 3 nodes whose 95% percentile bootstrap CI (2,000
stratified A8 draws) lies entirely below 0 (post hoc audit, `paper_negative_nodes/`); PC2: left isthmus cingulate (10
nodes), right posterior cingulate (9), right superior parietal (3, at the dorsal margin); PC3: left inferior temporal
(4), left lingual (4); none for PC1. PC2 and PC3 are largely reproduced by partial volume (see Fig. 5F). Estimates near
the medial wall are affected by the excluded nodes (170-node thickness-incomplete set): most negative-CI PC2 nodes lie
in or next to that set.

Node-level p values are two-sided bootstrap tail p, 2 × min(lower, upper tail count + 1)/(n + 1), from 2,000 stratified A8 bootstrap draws; 6 nodes have fewer usable draws (803–1,999) under the support rule (A8 amendment 3). The smallest attainable p is 2/2,001 ≈ 0.0010 (up to 2/804 ≈ 0.0025 for those 6 nodes); q is BH over 14,061 node × PC tests.
