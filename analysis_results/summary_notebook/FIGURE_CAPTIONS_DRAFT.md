# Paper 1 figure captions (draft)

Generated from the panel headers in `paper1_results_summary.ipynb` (edit there via `build_paper1_notebook.py`). CI methods and *n* are as stated in the source outputs; fill remaining gaps before submission. PC2 sign convention: positive = higher MD in outer than inner cortex.

## 1A — Column construction schematic (待完成)

Schematic of cortical column construction (to be drawn).

## 1B — Registration QC and cohort flow (最终)

**a**, cohort flow. **b**, T1–DWI boundary-based registration (bbregister) minimum cost for each participant, ranked; shaded band, cohort interquartile range; dashed line, cohort median; black dashed line, robust *z* = 3.5 threshold; circled points, automatic cost outliers (labelled). Lower cost indicates better registration.

## 1C — Method agreement summary (最终)

Subject-level agreement between sampling methods in the common cohort. **a**, subject median profile correlation (*r*); **b**, subject median symmetric normalized mean absolute error (sNMAE, %). Violins show individual participants; box, interquartile range; line, median. O2-Column and O2-FS are compared with O3 (definitions in Methods). *n* per comparison in the panel.

## 1S-1 — Vertex-level agreement maps (最终)

Vertex-wise Fisher-averaged profile correlation between methods on the fsaverage inflated surface (left lateral, left medial, right lateral, right medial). Vertices valid in < 80% of participants and the medial wall are gray. **Colour ranges differ between rows** (O2-Column vs O3: 0.98–1.00; O2-FS vs O3: 0.80–1.00) to show detail; values below the range are saturated.

## 1S-2 — Method difference vs curvature (最终)

Subject median profile MAE between methods as a function of subject-specific curvature bin. Line, median across participants; band, interquartile range across participants. Both comparisons share the axes.

## 1S-3 — Readout-time spot check (初步)

Effect of correcting the readout time in five participants. **a**, median absolute MD change divided by the CN reference SD at each depth; **b**, node-wise Pearson *r* between old and new MD at each depth. One line per participant (*n* = 5).

## 1S-4 — Geometry and age (最终)

Node-level age effects on cortical geometry in CN participants (*n* = 193–194 per node). Age slope per decade divided by the node SD, for thickness, curvature, absolute curvature and sulcal depth; violins show all ico4 nodes.

## 2A — Distance-dependent profile similarity vs null (初步)

**a**, profile-shape dissimilarity (1 − *r*) between column pairs as a function of white-surface geodesic distance for real data and the acquisition/sampling null (FWHM = 0 mm). Lines, median across participants; bands, interquartile range. **b**, residual local-excess similarity (real − null). *n* = 313.

## 2B — Matched-smoothness null (待完成)

Null model with smoothness matched to the measured effective FWHM (2.12 mm).

## 2C — Correlation length (最终（解释待定）)

**a**, distribution of the fitted correlation length λ across participants (full-data fits; acceptable fits only). **b**, split-half reliability: λ from fixed half 1 vs half 2; dashed line, identity. *n* = 313.

## 2D — DK boundary effect (最终)

Distance-matched difference in profile dissimilarity between column pairs across vs within Desikan–Killiany (DK) boundaries. Line, median across participants; band, interquartile range. *n* = 313.

## 2E — Point-sampling density sequence (初步)

Age-prediction performance (ΔR² over covariates, log MD) by point-sampling density; **a**, primary; **b**, thickness adjusted. Points, estimates; bars, 95% CI (participant bootstrap). Paired differences vs ico4 are given in the data table. Both panels share the *y* axis.

## 2S-1 — Effective smoothness (最终)

Effective smoothness (AFNI 3dFWHMx ACF effective FWHM) of DWI noise maps in 30 participants, for two noise maps (b0 difference, tensor residual) within two masks (brain; rasterized O3 cortical ribbon). Points, participants; black bar, median. Dashed line, matched FWHM used for the null model (tensor residual, cortical ribbon).

## 2S-2 — Alternative spatial representations (最终)

Paired ΔR² differences for alternative spatial representations (exploratory, uncorrected). Open circles, estimates; bars, 95% CI (participant bootstrap). Reference line at 0.

## 3A — Thickness-tertile profiles, before/after adjustment (待完成)

Mean MD–depth profiles by thickness tertile before and after local thickness adjustment.

## 3B — PCA-N loadings and variance (初步)

**a**, loadings of the young-reference PCA basis (PCA-N, *n* = 37 young CN) across relative cortical depth. **b**, fraction of profile variance explained by each component (first five shown). PC2 orientation: positive = higher MD in outer than inner cortex (sign of the stored PC2 loading reversed for display).

## 3C — PC score maps (待完成)

Group-mean PC1–PC3 scores on the fsaverage inflated surface.

## 3D — Spatial and depth increments (初步)

Paired gain in age-prediction ΔR²: spatial increment (column mean − region mean) and depth increment (region profile − region mean), in the primary and thickness-adjusted analyses. Points, estimates; bars, 95% CI (paired participant bootstrap). *n* = 196.

## 3S-1 — Example regions, raw vs adjusted (待完成)

Group-mean MD–depth profiles for three regions at the 10th, 50th and 90th percentile of regional thickness, before (solid) and after (dashed) thickness adjustment. Bands, 95% *t* CI of the across-participant mean. All panels share the *y* axis. *n* = 313. Uses the original Fig 3 regional adjustment; to be replaced by the task 4 local adjustment.

## 3S-2 — Component–thickness association and retention (最终)

**a**, within-participant spatial Spearman ρ between thickness and fixed PC1/PC2 scores (original Fig 3 PCA). **b**, spatial correlation between raw and thickness-adjusted scores; **c**, adjusted / raw spatial SD. Violins, participants; diamond and bar, median and 95% bootstrap CI (10,000 resamples). *n* = 313. Original two-component Fig 3 PCA basis.

## 3S-3 — All increments (table) (初步)

Supplementary table: paired ΔR² differences with 95% CI and Holm-adjusted *p* (38-test family).

## 4A — Model selection (最终)

Young leave-one-out mean log-likelihood difference relative to the selected model C1 (pooled slopes and log variance, predictive *t*). C2, unpooled; C3, normal predictive. Negative values favour C1. Points, estimates; bars, 95% CI. *n* = 37 young CN.

## 4B — Young calibration (最终)

Calibration in young CN leave-one-out predictions: proportion of node values within ±2 of the predictive distribution, for each PC and candidate model. Dashed line, nominal 95.45%. Z distributions / QQ plots are not saved and are therefore not shown.

## 4C — Z2 stratified calibration (最终)

Calibration of the selected Z2 model in older CN by age band and PC: ±2 coverage (%) in each stratum (nominal 95.45%); colour scale centred on the nominal value. *n* per band in the axis labels.

## 4D — Normative age curves (待完成)

Normative centiles by age.

## 4S-1 — PCA-N vs M01u (table) (最终)

Supplementary table: leave-one-out MLL of PCA-N candidates and of the original depth-wise models (M01u).

## 4S-2 — Projection residual (最终)

**a**, quantiles of the per-participant projection residual (variance outside PC1–PC3) in young (leave-one-out) and older CN. **b**, mean squared residual by depth. Age slope of the residual in older CN (per decade, 95% CI, *n* = 156) is given in **a**.

## 5A — T by age band (初步)

Mean deviation from the young reference (T) by age band for PC1–PC3. Points, point estimates; two-sample bootstrap 95% CIs are pending. *n* per band on the axis. PC2: positive = higher MD in outer than inner cortex.

## 5B — Z2 age trajectories (初步)

**a**, Z2 model mean trajectory of whole-cortex PC1–PC3 scores with age (one axis per PC). **b**, reconstructed depth-band log MD trajectories. Curves are point estimates; bootstrap uncertainty is pending. Shaded, 55–75 years. *n* = 193 CN. PC2: positive = higher MD in outer than inner cortex.

## 5C — 55→75 change maps (待完成)

Node-level change from 55 to 75 years in T-equivalent units (young-reference SD) for PC1–PC3 on the fsaverage4 inflated surface (ico4 nodes; left lateral, left medial, right lateral, right medial). Node-level values are point estimates; no node-level inference is shown. Diverging scales are symmetric around zero: the primary version uses a separate 98th-percentile limit for each PC, and a companion version uses ±0.6 for all three PCs. Values beyond the limits are saturated. Medial wall and excluded or unavailable nodes are flat #EEEEEE and labelled “无数据” (no data). PC2: positive = higher MD in outer than inner cortex. PC2 and PC3 may be affected by partial volume (5F), and estimates near the medial wall may be affected by excluded nodes. Thin black outlines for spatially coherent nodes whose 95% CI is entirely below zero will be added after the C-part check is complete.

## 5D — DK regional inference (待完成)

Regions with BH-FDR-significant 55→75-year change across 68 DK regions × PC1–PC3 (204 tests). Supplementary table: `normative_pcan/aging_T/TableS_A8_DK68.csv` (also `.xlsx`) gives Δ in young-reference SD units, percentile bootstrap 95% CI, q and significance by hemisphere. The accompanying `FigS_A8_DK_forest` shows the same estimates and the bilateral V2 R9 model-A depth-contrast simulated/observed slope fraction (point estimate; repeated for both hemispheres in the table). Signed negative V2 fractions appear as open circles at zero on the displayed 0–1 axis; no V2 region is missing in this run. See the separate supplement caption for the complete DK abbreviation key. No inter-region pairwise comparisons were performed; Yeo 7 and Mesulam summaries await the A10 atlas choice.

## 5E — Depth contrast (最终)

Age effect on the depth contrast (outer − inner MD) in CN (*n* = 193). Model A, age only; model B, adjusted for ribbon-mean MD. Original and shifted depth-band boundaries. 1 µm²/ms = 10⁻³ mm²/s. Points, estimates; bars, 95% CI. Bootstrap comparisons of A − B in the data table.

## 5F — Partial-volume simulation (待完成)

—

## 5G — Ageing mechanism strata (待完成)

—

## 5S-1 — T node maps and noise floor (待完成)

—

## 5S-2 — Within-region patterns (待完成)

—

## 5S-3 — Cytoarchitecture (待完成)

—

## 6A — Deviation burden by diagnosis (初步)

Deviation burden (percentage of node × PC values with |Z| > 2) in cohort G by diagnosis. Points, participants; open circle and bar, median and IQR.

## 6B — Primary tests (初步)

Preregistered primary tests. **a**, difference in deviation burden (percentage points) for MCI − CN and AD − CN; **b**, association of global cognition with burden (per SD). Points, estimates; bars, 95% CI (HC3). Holm-adjusted *p* shown for the three primary tests. *n* = 177 (a), see data table (b).

## 6C — Comparison with regional MD and thickness deviations (待完成)

—

## 6D — Individual examples and overlap (待完成)

—

## 6S — Cognitive domains (初步)

Association of deviation burden with domain-specific cognition (standardized β per SD burden; exploratory, uncorrected). Open markers; bars, 95% CI. Circles, R7-B covariates; squares, additionally adjusted for diagnosis.
