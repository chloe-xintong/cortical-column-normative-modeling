# R9 node-level depth contrast stratified by A9 predictors (2026-12-06; post hoc, descriptive)

Requested after viewing 5G (A9). Not preregistered; does not change any registered result.

Outcome maps (observed CN, n = 193; 4,517 nodes = R9 node mask): node-level age slope of the depth contrast
C = outer (indices 4–7) − inner (13–16) mean MD (10⁻³ mm²/s per decade), nodes' complete 21-depth profiles only.
- Model A: C ~ age/10 + sex + local node thickness.
- Model B: model A + local node ribbon-mean MD (all 21 depths).
Check: with the V2 common missing-sample mask, model A must reproduce `v2_simulation/posthoc/b_node_maps.csv::R9_A_slope_obs`.

Predictors as A9 (`normative_pcan/aging_T/run_a9.py`): outer (0–35%) CSF-fraction age slope (FAST), fsaverage sulc,
fsaverage curv, restricted to the 4,517 nodes. Fixed quintile bins over these nodes (node index as tie breaker).
- Quintiles: mean node slope per bin; 95% CI from a participant bootstrap (2,000 draws, seed 1969; the node maps are
  refitted in each draw).
- Spearman correlation of each outcome map with each predictor, raw and DK-demeaned (as A9); bootstrap CI as above;
  spin p from 1,000 rotations (`run_a9.spin_maps`, seed 20261209), the predictor map rotated.

Pending (not run): panel (a) redone with a surface-based CSF increase, and partial Spearman correlations of each
outcome with sulc controlling for surface-based CSF increase and local thickness (spin test). These wait for the
surface-based CSF map.
