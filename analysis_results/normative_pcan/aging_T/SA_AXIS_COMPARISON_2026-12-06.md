# Regional comparison with the sensorimotor–association axis and the thickness age-slope map (2026-12-06; post hoc, descriptive)

Written before any result was computed. Not preregistered; does not change any registered result.

Reference maps
1. S–A axis (Sydnor et al. 2021, Neuron), fetched from neuromaps (`source='sydnor2021', desc='SAaxis'`, fsLR 32k).
   Resampled to fsaverage 164k with the HCP fsLR→fsaverage registration spheres shipped by neuromaps (nearest vertex on
   the sphere; no workbench available), then read at each ico4 node's `fsaverage_vertex_id` (as A9), and averaged per DK
   region (fsaverage `aparc.annot`, 34 regions × 2 hemispheres).
2. Thickness age slope (this sample, CN): per-node OLS of thickness on age/10 + sex (mm per decade).

Outcome maps
- A8 PC1 Δ (55→75 years, young-reference SD units; `a8_node_delta_point.csv`, 4,687 nodes).
- R9 model A node slope of the depth contrast (`figure6_modeling/outputs/r9_node_strata/node_slopes.csv`, 4,517 nodes).
- PC2 and PC3 Δ for reference only: both are largely reproduced by partial volume (Fig. 5F), so their correlations are
  not read as tissue effects.

Statistics
- Spearman ρ of each outcome with each reference map, over nodes where both are finite.
- Node level: spin test, 1,000 rotations of the reference map (`run_a9.spin_maps`, seed 20261209).
- DK level (68 regions, region mean): spin test with 1,000 rotations of region centroids (sphere coordinates of the mean
  fsaverage position, nearest-centroid reassignment; Vázquez-Rodríguez 2019), same seed.
- p_spin = (1 + #|ρ_null| ≥ |ρ_obs|) / (1 + 1,000). No multiplicity correction; descriptive.

Output: `sa_axis/` (maps, correlations.csv, run_metadata.json) and a 5D supplementary figure `FigS_5D_SA_axis`.

## Deviations from the plan above (fixed in the code before it was run; written up after the run)
- A8 maps use `PC*_delta_T_equivalent` (the T-equivalent units of A9 and TableS_A8_DK68), not young-reference SD units.
- Thickness slope uses all 193 CN (37 young + 156 older; age 28–78), the same cohort as R9.
- 48 of the 4,687 nodes fall on the source map's medial wall (value 0) and are excluded from S–A correlations.
- Spin correlations recompute ρ over the nodes that are finite after rotation.

## Results (`sa_axis/correlations.csv`; scripts `run_sa_axis.py`, `build_5d_sa_axis.py`)
Mapping check: DK means put pericalcarine, cuneus and lingual at the sensorimotor end and pars orbitalis, rACC, MTG and
rMFG at the association end, as expected. 84% of nodes have a negative thickness age slope.

| reference | outcome | node ρ (p_spin) | DK ρ (p_spin) |
|---|---|---|---|
| S–A axis | A8 PC1 Δ | 0.13 (0.33) | −0.08 (0.67) |
| S–A axis | R9 model A | −0.04 (0.61) | −0.35 (0.16) |
| thickness slope | A8 PC1 Δ | 0.11 (0.08) | 0.22 (0.19) |
| thickness slope | R9 model A | 0.02 (0.52) | −0.07 (0.80) |
| reference: S–A axis | PC2 / PC3 | 0.12 (0.47) / 0.15 (0.19) | −0.06 (0.86) / 0.12 (0.57) |
| reference: thickness slope | PC2 / PC3 | 0.05 (0.64) / 0.09 (0.08) | −0.24 (0.44) / −0.24 (0.12) |

None of the correlations is distinguishable from spatial autocorrelation (all p_spin ≥ 0.08). The regional pattern of
PC1 change and of the depth-contrast slope does not follow the S–A axis or the regional pattern of thinning in this sample.

## Caption: FigS_5D_SA_axis
Regional MD change compared with the sensorimotor–association (S–A) axis and with cortical thinning. Each point is one
Desikan–Killiany region (circles, left; triangles, right hemisphere; region means of ico4 node values). Columns: A8 PC1 Δ
from 55 to 75 years (T-equivalent); age slope of the outer-minus-inner depth contrast (R9 model A, 10⁻³ mm²/s per
decade); PC2 and PC3 Δ (open symbols), shown for reference only because both are largely reproduced by partial volume
(Fig. 5F). Rows: S–A axis rank (Sydnor et al. 2021, via neuromaps, resampled from fsLR to fsaverage); thickness change from
55 to 75 years in this sample (per-node OLS on the A8 natural spline of age + sex, 193 CN; mm). Text: Spearman ρ at DK (68 regions) and node level (≤4,687
nodes), with two-sided p from 1,000 spherical rotations of the reference map (region centroids for DK). Post hoc and
descriptive; no multiplicity correction.

## Change after results were seen (2026-12-06): thickness reference matched to the A8 age range
Proposed **after** the results above had been seen. The primary thickness reference is now the thickness change
from 55 to 75 years, Δ = ŷ(75) − ŷ(55). It comes from a per-node OLS of thickness on the A8 natural spline of age
(`v4z.natural_spline`, knots `v4z.spline_knots` over all 193 CN, df = 2) + sex, so sex cancels. This is the same
age basis and age contrast as A8. Spearman correlations recomputed at node and DK level with the same 1,000 rotations
(same seed and draw order, so the S–A rows are unchanged). The full-age linear slope is kept as a sensitivity analysis
(`role` column in `correlations.csv`). The figure's second row now shows Δ. The two thickness maps agree at node
level (Spearman 0.76). One DK outlier: lh temporal pole Δ = +0.29 mm.

| outcome | node ρ (p_spin), Δ 55→75 | DK ρ (p_spin), Δ 55→75 | sensitivity, linear: node / DK |
|---|---|---|---|
| A8 PC1 Δ | 0.07 (0.15) | 0.19 (0.29) | 0.11 (0.08) / 0.22 (0.19) |
| R9 model A | 0.00 (0.98) | −0.07 (0.80) | 0.02 (0.52) / −0.07 (0.80) |
| reference: PC2 | 0.06 (0.50) | −0.28 (0.35) | 0.05 (0.64) / −0.24 (0.44) |
| reference: PC3 | 0.08 (0.03) | −0.22 (0.15) | 0.09 (0.08) / −0.24 (0.12) |

The conclusion is unchanged for the primary outcomes: neither PC1 Δ nor the depth-contrast slope tracks regional
thinning beyond spatial autocorrelation. The PC3 node correlation (ρ = 0.08, p_spin = 0.03) is in a reference-only,
partial-volume-affected component, is small, is uncorrected across 32 tests, and is not interpreted.
