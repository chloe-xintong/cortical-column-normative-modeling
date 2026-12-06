# A8 bootstrap amendment 3: minimum young support per node and draw (2026-12-06)

Post hoc numerical repair, proposed **after** inspecting the saved A8 draws and the summaries built from them. Not
preregistered. It changes how existing draws are summarized. It does not change the draws, the seeds, the point
estimates or the test definitions. Diagnostics (read-only): `a8_wild_diagnostic/` (`diagnose.py`, `support_rule.py`).

## What was found
- 72 node-PC cells in 70 of the 2,000 saved draws have |Δ T-equivalent| > 20 (largest 1.1 × 10¹⁴, draw 805). The point
  estimates range from −0.55 to 1.20.
- They occur at four nodes, all in the 170-node thickness-incomplete exclusion set, all with the fewest usable
  participants of any node (18–41 of 193; 5–10 usable young) and near-zero minimum thickness (0.01–0.09 mm):
  456 (lh posterior cingulate), 1796 (lh posterior cingulate), 3537 (rh caudal anterior cingulate), 3575 (rh posterior
  cingulate).
- Mechanism: T-equivalent = Δ / young SD. In the affected draws only 1–3 distinct young participants have usable data
  at the node, so the resampled young SD is near zero. With a single distinct young participant the SD is exactly 0 in
  principle, but rounding makes it a tiny positive number. Fallback 1 (amendment of 2026-12-05) therefore does not
  trigger, and the result depends on the numerical environment. The full-sample design condition numbers of these
  nodes are unremarkable (15–18), so the problem is the denominator, not the Z2 fit.
- Effect on the reported summaries is negligible.
  - Whole-cortex Δ CIs (plain mean over nodes per draw): PC1 upper bound 0.4366 → 0.4343 with the 72 cells missing,
    all other bounds within 0.0002.
  - DK p/q: only rh posterior cingulate PC2 changes (p 0.564 → 0.582).
  - FDR counts unchanged: 67 / 54 / 49; no decision changes.
  - The values > 20 are not separated from the rest by a gap: 166 draws have a maximum between 5 and 20. A value
    threshold would be arbitrary.

## Rule
For each draw and node, count the distinct young participants in that draw's resample who have usable data at the
node. Usable means finite thickness and a finite 21-depth log-MD profile, which does not depend on the basis. If fewer
than 4, all three PC cells of that node are set to missing in that draw. Missing cells are left out of region and
whole-cortex means, and out of the node CI and p for that draw (percentiles and tail counts over the remaining draws).
The rule supersedes fallback 1 wherever both apply; fallbacks 1 and 2 stay in force otherwise.

Why 4: across all node-draw cells, the share with |Δ| > 5 is 3.4% at 1 distinct young participant, 19.5% at 2, 4.4%
at 3, and ≤ 0.1% from 4 upward. At < 4 the rule flags 2,818 cells (0.03%) at 6 nodes, catches all 72 cells with
|Δ| > 20 and 247 of 250 with |Δ| > 5. The largest remaining |Δ| is 5.4. The cut-off was chosen from these data.

## Application
The rule is applied in `summarize_a8_bootstrap.py`, which then regenerates `a8_node_delta_bootstrap.csv`,
`a8_dk68_inference.csv` and `a8_bootstrap_metadata.json` (with the number of flagged cells, draws and nodes). The
whole-cortex and depth trajectory files use raw scores, not T-equivalents; they are unaffected and are rewritten
unchanged. Downstream products read these files or the draws: TableS_A8_DK68, the 5D forest and supplement, A9, the
negative-node audit and the age-scale analysis. They are rechecked after application, and any change is reported.

## Result of application (2026-12-06; after the record above was committed as 3881715)
`summarize_a8_bootstrap.py` with `MIN_YOUNG = 4`: 2,818 node-draw cells set to missing, in 1,613 draws, at 6 nodes
(456, 1796, 1879, 3537, 3540, 3575). Draws kept per node: 1,965, 1,572, 1,997, 803, 1,999, 846. For nodes 3537 and
3575 more than half of the draws are dropped, so their node intervals are conditional on the resamples with enough
young support. They are likely too narrow and should not be interpreted.
- Whole-cortex Δ T-equivalent 95% CI: PC1 [0.2899, 0.4366] → [0.2899, 0.4340]; PC2 [0.1541, 0.3025] →
  [0.1549, 0.3028]; PC3 [0.1228, 0.2353] → [0.1228, 0.2349]. Point estimates unchanged; all bounds stay > 0.
- DK: FDR counts 67 / 54 / 49 unchanged; no decision changes. CIs changed in 10 region-PC cells, all in the posterior
  and caudal anterior cingulate. The largest change is rh posterior cingulate PC2, [−0.416, 0.096] → [−0.156, 0.104].
- Node level: PC2 nodes with CI entirely < 0 go from 27 to 26 (node 3575 drops out; it was in a 2-node piece, so the
  5C outlines of pieces ≥ 3 nodes are unchanged). PC1 0 → 0, PC3 13 → 13.
- Whole-cortex and depth trajectory files: identical.
- Regenerated downstream: `TableS_A8_DK68.csv/.xlsx`, `FigS_A8_DK_forest`, `supplement_5d_dk68_pc123.csv` (60 cells
  each, CIs and q only).
- Not regenerated: these products read the draw files directly, so this summary change does not reach them; their
  update is pending a decision.
  - A9 (`run_a9.py`).
  - The negative-node audit (`paper_negative_nodes/`).
  - The age-scale analysis, which uses its own |T-eq| > 20 rule.

## Downstream products switched to the rule (2026-12-06)
- A9 (`run_a9.py`, `run_a9_csf_partial.py`): CIs move by ≤ 0.0065. No quintile or correlation CI changes whether it
  excludes 0. Spin p is unchanged (the spin test does not use the draws).
- Negative-node audit (`paper_negative_nodes/`): PC2 27 → 26 (node 3575), PC3 13. Details in its README.
- Age-scale analysis: the |T-eq| > 20 rule is replaced by this rule; draws recomputed. See `AGE_SCALE_2026-12-06.md`.
- Not switched: `figure6_modeling/surface_csf/analyze_surface_csf.py` also reads the draws. That analysis is still
  running and is left for its owner.

## Switching surface_csf (B3) to the rule (record written 2026-12-06, before the change and the rerun)
- Scope: `figure6_modeling/surface_csf/analyze_surface_csf.py`, function `outcome_maps` (stage B3). This is the only
  stage that reads the A8 draws. B2, B4 and B6 do not use them.
- Change: after loading the draws, set cells flagged by `summarize_a8_bootstrap.support_flags()` (MIN_YOUNG = 4) to
  missing. The node bootstrap CIs and quintile/correlation CIs then use the remaining draws, as in A9.
- Timing, stated plainly: the B3 outputs from the unmodified rule (`outputs/surface_csf/b3_*.csv`, 16:14) already
  existed. While checking the node mask for this record, the first rows of `b3_correlations.csv` were seen. This
  switch is therefore made **after results were seen**.
- Expected effect, checked before the rerun: all six flagged nodes (456, 1796, 1879, 3537, 3540, 3575) lie outside the
  4,517-node R9 mask that B3 uses, so the change cannot alter any B3 value. The rerun is for consistency, and any
  difference from the existing files is reported.
- Result (rerun after 55e5dd6): 0 flagged cells inside the B3 mask. `b3_correlations.csv`, `b3_partial_sulc.csv`
  and `b3_quintiles.csv` are byte-identical to the previous files. The script change (rule plus `np.nanmean` for
  quintile draw means) is in the working copy of `analyze_surface_csf.py`, which is not yet tracked by git (owner's
  work in progress).
