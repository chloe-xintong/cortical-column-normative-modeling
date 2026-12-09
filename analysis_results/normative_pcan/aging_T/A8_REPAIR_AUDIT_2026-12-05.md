# A8 bootstrap repair audit (2026-12-05)

The 2,000 fixed-seed draws and all preregistered test thresholds were retained.
Two post-failure fallbacks were disclosed in
`A8_BOOTSTRAP_SD_AMENDMENT_2026-12-05.md`:

1. If the resampled 37-person young-score SD was undefined at a node/PC cell,
   use the original 37-person SD projected on that draw's aligned basis. This
   affected 656 node/PC cells in 199 draws.
2. If the fitted Z2 delta was undefined at a node/PC cell, use the original
   full-CN A8 point delta. This affected 78 cells in 25 draws.

These are sparse-cell estimation fallbacks, **not merely floating-point
stability fixes**. They do not change the target definition or the FDR decision
rule, but they make the affected bootstrap cells conditional on original-sample
estimates and can narrow intervals. The two fallback categories overlap in
some draws: 212 unique draws were affected, and 1,788 were unaffected.

As a sensitivity check, all draws were compared with the 1,788 draws with no
fallback. Whole-cortex 55–75-year T-equivalent delta and percentile CI:

| PC | Point | Full 2,000-draw CI | Unaffected-draw CI | Maximum CI-endpoint shift |
|---|---:|---:|---:|---:|
| 1 | 0.3472 | [0.2899, 0.4366] | [0.2918, 0.4361] | 0.0019 |
| 2 | 0.2172 | [0.1541, 0.3025] | [0.1536, 0.3022] | 0.0005 |
| 3 | 0.1709 | [0.1228, 0.2353] | [0.1244, 0.2356] | 0.0016 |

This comparison changes the draw set, so it is a diagnostic rather than a
literal before/after result: the failed draws had no finite result before
repair. All six CI bounds remain above zero. Excluding the 212 affected draws
gives 67/53/49 passing regions, versus 67/54/49 with all draws. One borderline
decision changes: right entorhinal PC2 has q = 0.0492 with all draws and
q = 0.0510 with unaffected draws. Thus the broad whole-cortex result is stable,
but **not every regional FDR decision is unchanged**.

Of the 204 DK region-by-PC tests, 170 pass BH-FDR q < 0.05: PC1 67/68, PC2
54/68, PC3 49/68. PC1 is nearly cortex-wide. The nonsignificant PC2/PC3
entries are spread across frontal pole, orbitofrontal, cingulate,
parahippocampal, and some occipital regions; this is a descriptive summary of
the table, not a spatial cluster test. The only nonsignificant PC1 entry is
right lateral orbitofrontal (q = 0.0589).

Sources: `a8_bootstrap_metadata.json`, `a8_node_delta_point.csv`, all 2,000
`a8_bootstrap/draw_*.npz`, and `a8_dk68_inference.csv`.
