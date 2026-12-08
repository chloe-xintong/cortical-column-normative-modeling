# A10 extension: BigBrain layer thickness, histological gradient, T1w/T2w myelin (exploratory validation; S5-9)

Written and committed 2026-12-08, before any of the maps below is related to any outcome.

**Status.** Exploratory validation, added **after** the Mesulam and layer-IV-share results (Steps 2–3, amendments
1–4) had been seen. Young-CN baseline only. Not part of the prespecified 64-test family or any other family.

## 1. Reference maps

All sampled at the fsaverage vertex of each A8 ico4 node (`atlas_nodes.csv: fsaverage_vertex_id`, as Step 1 for
layer IV), then averaged within DK regions (68, as `atlas_dk68.csv`). Medial wall / excluded nodes as the main
analysis (outcomes are missing there).

1. **BigBrain histological gradient G1** (Paquola et al. 2019; BigBrainWarp fsaverage 164k,
   `tpl-fsaverage_hemi-{L,R}_den-164k_desc-Hist_G1.shape.gii`, public Sciebo share HoKucnh8zFpSbKF, downloaded
   2026-12-08; MD5 in `source/SOURCE_MANIFEST.csv`). Orientation fixed before use: sign chosen so that the node mean
   over Mesulam *idiotypic* nodes is greater than over *paralimbic* nodes (primary sensory end positive).
2. **BigBrain layer thickness** (Wagstyl et al. 2020; the Step 1 BigBrainWarp layer I–VI files). Three relative maps,
   valid only where all six layers are finite, non-negative and sum > 0 (Step 1 rule):
   - supragranular share = (I + II + III) / (I + … + VI);
   - infragranular share = (V + VI) / (I + … + VI);
   - supra/infra ratio = (I + II + III) / (V + VI) (valid where V + VI > 0).
   Layer-IV share was tested in Step 2 and is not repeated.
3. **T1w/T2w myelin map** (Glasser; neuromaps `hcps1200 / myelinmap / fsLR / 32k`, neuromaps 0.0.7), transformed to
   fsaverage 164k with `neuromaps.transforms.fslr_to_fsaverage` (default linear interpolation), then sampled as above.

## 2. Outcomes (identical to Step 2, `run_baseline.py`)

37 young CN, node maps = mean over participants; DK = mean of node values in the region:
depth contrast (outer 20–35% − inner 65–80% MD, ×1000), Fig 3 spatial-PCA "gradient" (PC1) and "ends − middle" (PC2).

## 3. Statistics

- Node (4,687) and DK (68) levels; Spearman ρ between each reference map and each outcome.
- Spin test: 10,000 rotations, rotation i = `Rotation.random(default_rng(20261209 + i))` (as Step 2 / amendment 3),
  hemisphere-mirrored for rh, nearest-neighbour reassignment on the fsaverage sphere (node) or DK centroids (DK);
  the reference map is rotated.
- Thickness-controlled version: partial Spearman with **young-CN** mean local thickness (37 participants; note:
  Step 2 used the 193-CN mean thickness and also sulc) — ranks of map and outcome each residualised on the rank of
  thickness (with intercept), Pearson r of the residuals (`residual_rank`, as Step 2); spin of the residualised
  reference map.
- p: two-sided `(1 + #|null| ≥ |obs|) / (N + 1)`, except the pre-stated directional expectations below, which are
  one-sided in the expected direction `(1 + #null ≥ obs) / (N + 1)`.
- Directional expectations (stated now): depth contrast is positively related to T1w/T2w (raw and thickness-
  controlled, node and DK: 4 one-sided tests). (Positive relation with layer-IV share was the Step 2 expectation; not
  re-tested.) All other tests are two-sided without direction.
- Family: 5 maps × 3 outcomes × 2 levels × {raw, thickness-controlled} = 60 tests, one BH-FDR over these 60 only, not
  combined with any other family. No other sensitivity analysis.

## 4. Outputs (`a10/`)

`extension_maps_nodes.csv`, `extension_maps_dk.csv` (reference maps), `extension_results.csv` (ρ, spin p, q, and the
thickness-controlled ρ, spin p, q), `FigS_A10_extension_dot.{png,pdf}` (dot plot: rows = reference maps, x = ρ, node
and DK columns, thickness-controlled next to raw), `FigS_A10_extension_scatter.{png,pdf}` (depth contrast vs the
reference map with the largest |ρ| at node level: nodes small points, DK open large points), `EXTENSION_RESULTS.md`
(results only). Script: `scripts/run_extension.py`.

## Deviation (2026-12-08, before any map was related to any outcome)

`neuromaps.transforms.fslr_to_fsaverage` calls Connectome Workbench (`wb_command`), which is not available on the
cluster and could not be installed. The T1w/T2w map is therefore transformed with the equivalent operation done in
Python: the neuromaps fsLR→fsaverage registration sphere (`source/tpl-fsLR_space-fsaverage_den-32k_hemi-{L,R}_sphere
.surf.gii`, the file Step 1 used for Mesulam) and its triangles; each target fsaverage vertex takes the barycentric
(linear) interpolation of the three fsLR vertices of the sphere triangle that contains it (ray through the sphere
centre), which is what neuromaps' default `method='linear'` does through `wb_command -metric-resample ... BARYCENTRIC`.
Vertices with a missing / zero (medial wall) value at any of the three fsLR vertices are set missing. Step 1 used the
same sphere for Mesulam but with nearest-vertex assignment, because Mesulam is categorical; T1w/T2w is continuous.
