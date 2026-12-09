# Post hoc BH-FDR on existing spin-test families (2026-12-08)

**Post hoc supplement.** The families below were originally reported with raw spin p only (1,000 rotations, floor
1/1,001). BH-FDR is now added **within each family**, using only the saved spin p. No permutation is re-run, and the
original output files are not overwritten. Each family gets a new file, `<original name>_with_q.csv`, with a column
`q_BH_posthoc`. Written and committed (aaec28b) before the q values were computed; q values computed and committed in ac1ac7f.

| Family | Source file | Tests |
|---|---|---|
| A9 ageing × predictor (CSF increase, sulc, curvature; ± DK demeaning) | `normative_pcan/aging_T/a9_correlations.csv` | 18 |
| R9 node-stratum correlations | `figure6_modeling/outputs/r9_node_strata/correlations.csv` | 12 |
| V2 partial-volume post hoc b/c | `figure6_modeling/outputs/v2_simulation/posthoc/bc_spatial_correlations.csv` | 12 |
| V2 post hoc f (geometry controlled) | `figure6_modeling/outputs/v2_simulation/posthoc/f_geometry_controlled_correlations.csv` | 16 |
| Surface CSF B3 correlations | `figure6_modeling/outputs/surface_csf/b3_correlations.csv` | 10 |
| Surface CSF B3 partial (sulc) | `figure6_modeling/outputs/surface_csf/b3_partial_sulc.csv` | 5 |

Notes:
- Many of these tests sit at the 1,000-rotation floor. The minimum attainable q in a family is m / (1,001 × k), where
  k is the number of tests at the floor, so q here is limited by permutation resolution.
- `a9_csf_correlations_partial.csv` (3 tests) has no spin p and is not included; spin p is not added at this stage.
