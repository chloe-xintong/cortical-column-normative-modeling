# Figure 6 modeling

The spatial pooling bandwidth is measured along the retained-node graph built
from `fsaverage4` white-surface coordinates. Graph edges have Euclidean lengths
in white-surface millimetres, and shortest paths define the geodesic distance.
Thus the selected 5 mm is a Gaussian kernel bandwidth on `fsaverage4` white,
not a sphere or individual-surface distance. Kernel weights are truncated at
three bandwidths. For comparison, the Figure 5 patch geometry is measured on
the full-resolution `fsaverage` white mesh; its reported 2.8 mm is a patch
radius summary, not a Gaussian bandwidth. The 3.9 mm sphere measurement should
not be compared with the white-surface 5 mm bandwidth.

## Preregistration and interim analysis

The A versus D interim result was exploratory and was viewed before the formal
R1 decision. R1 was committed in advance in `PREREGISTRATION.md`. Its
application is mechanical, using the complete Task 2 output from Slurm array
368976 and its dependent aggregation, and the interim result does not enter
that decision.

## Log-scale Task 4 run

The log-scale nested LOO may run before formal R1. Its full results remain
embargoed until R1 is determined. If R1 selects B, the run is invalid for
model selection and that disposition must be recorded here.

R1 selected D, and the log-scale run is eligible for R3 and R4. The
young-control LOO mean negative log predictive density was higher for B
than for A and D. The B-A confidence interval included zero. One possible
explanation is that the plug-in warped predictive distribution does not
propagate uncertainty in the fitted warp parameters, which may be substantial
with 37 participants. This mechanism was not tested.

Thickness remains in the main models based on Figure 3 and the prespecified
design constraint. The M00 and M01 thickness ablation is descriptive and
does not enter R3 or R4. In the ablated M01, bandwidth is independently
selected inside each outer training fold.

At Stop 2, the preregistered rules recommend M01. M01 improves MLL over M00
and its two-sided coverage is closer to the 95.45% target (R3). With
pooling selected, M11 is compared with M01 and does not meet the
noninferiority margin (R4). This recommendation is pending confirmation.

## Follow-up after R1

If D is confirmed, repeat the delta consistency analysis with log-scale
predictive T and compare with the existing linear-scale results. If B is
confirmed, use the shared age- and sex-stratified five-fold OOF design for
older controls and all available older controls per position for patient
scoring, as recorded in the preregistration amendment.

The older-control outer-depth tail calibration favors the log scale.
The final stage-two scale remains a Task 6 decision.

## M01 implementation details (confirmed from `task4.py`, 2026-11-25)

(a) **Log-variance pooling has no bias correction.** `pool_with_weights` averages
`log s²` across the kernel with precision `1 / trigamma(ν/2)` and exponentiates.
Under Gaussian OLS, E[log s²] = log σ² + ψ(ν/2) − log(ν/2). For outer-LOO
training fits (ν = 33) that offset is −0.0306, so fully pooled variances are
about 3.0% too small (predictive SD about 1.5% too small). Because the weights
include the centre node itself, the actual shrinkage toward that limit depends
on the kernel's effective size. Unpooled fits (b = 0) are unaffected. The Task 4
result was obtained without the correction.

(b) **Pooled predictive variance uses unpooled leverage.** `predict_depths`
returns `σ̃² · (1 + h)` with `h = x₀ᵀ (XᵀX)⁻¹ x₀` from the node's own design (the
intercept included), and a Student t with the local residual df (n − p). This
overstates parameter uncertainty after pooling, so it is conservative. The t
density is a working approximation for pooled fits.

(c) **Intercept construction.**
- `pool_intercept=True` (selected in all 37 outer folds): the intercept is
  pooled exactly like a slope, i.e. kernel × 1/SE²(β̂₀) weighted, separately
  from the slopes. The prediction is β̃₀ + x₀ᵀβ̃. The intercept is the value at
  thickness 0, so its SE is dominated by thickness-slope extrapolation. The
  implied mean at the node's covariate centre is therefore not the kernel
  average of local means.
- `pool_intercept=False`: **known defect.** The local OLS intercept is kept
  unchanged and combined with pooled slopes. It is *not* re-centred as
  β̃₀ = ȳ − x̄ᵀβ̃. On a 30-mm test neighbourhood at b = 5 mm, the prediction at
  the node's own covariate mean differed from ȳ by a median of 0.37 σ (90th
  percentile 0.68 σ, maximum 1.22 σ). In the nonnested Task 4 curve, MLL for
  this option worsens monotonically with bandwidth (−7.26 at 3 mm to −6.88 at
  24 mm, versus −7.42 unpooled). The nested choice "pool the intercept" in
  37/37 folds is therefore a comparison against a defective alternative. It
  is not evidence that intercept smoothing beats a correctly centred unpooled
  intercept.

## R6 smoothing-bias check (`smoothing_bias.py`, job 370232)

Read-only on the Task 4 log-scale nested LOO shards. z̄ is the mean young-control
LOO z per node and depth, averaged within depth band. R6 is evaluated per band.
Variance threshold: 0.25/37 = 0.0068.

| band | SD z̄ M00 | SD z̄ M01 | Var excess (M01 − M00) | \|z̄\|>0.5, M01 | R6 |
|---|---|---|---|---|---|
| outer  | 0.007 | 0.194 | 0.0376 | 1.62% | triggered |
| middle | 0.008 | 0.195 | 0.0378 | 2.16% | triggered |
| inner  | 0.009 | 0.166 | 0.0273 | 0.81% | triggered (variance) |
| all    | 0.006 | 0.166 | 0.0274 | 0.98% | triggered (variance) |

The bias is local, not global (overall mean z̄ for M01 is 0.003). It follows
folding: in the middle band, z̄ is −0.044 in the most negative curvature
quartile and +0.060 in the most positive. The map shows alternating stripes
along the pre/postcentral gyri. Nodes one ring from the mask edge have
z̄ = +0.08 to +0.10, and ring-2 nodes −0.02 to −0.06. Regional means are
largest in medial orbitofrontal (−0.094; 9.2% of nodes |z̄| > 0.5),
lateral orbitofrontal, entorhinal and frontal pole (+0.107).

## Correction of the pooling code and Task 4 rerun (2026-11-25)

This is a **correction of a code defect, not a change of plan**. Grid, rules,
seeds and folds are unchanged. The original output remains in
`outputs/task4_log/`; the corrected run is `outputs/task4_log_corrected/`
(Slurm 370233/370234).

Corrected implementation (`task4.py`, `centered=True`, `variance_correction="digamma"`):
- Covariates are centred at each node on the mean of that node's training rows,
  before fitting and pooling. The intercept is then the local mean ȳᵢ.
  - Unpooled intercept: prediction = ȳᵢ + (x₀ − x̄ᵢ)ᵀβ̃ᵢ.
  - Pooled intercept: prediction = Σⱼ wᵢⱼ ȳⱼ / Σⱼ wᵢⱼ + (x₀ − x̄ᵢ)ᵀβ̃ᵢ. These are
    kernel weights only, with no precision weighting.
  - Slopes are pooled as before, with kernel × 1/SE² weights.
- Log-variance pooling subtracts ψ(ν/2) − log(ν/2) from each log s² before
  averaging. This is the full-pooling limit, i.e. multiplying by
  exp(log(ν/2) − ψ(ν/2)). Nearby nodes share the same participants, so their
  s² are correlated and this factor tends to over-correct. The uncorrected
  estimator is kept as a control (M01nc, M11nc: same chosen bandwidth, no
  correction).
- M01u is the R6 sensitivity model: a centred, unpooled intercept with pooled
  slopes and variance. Its bandwidth is chosen by the same inner LOO,
  restricted to unpooled-intercept options.
- Tests: centred and uncentred unpooled fits predict identically. At b = 0,
  both intercept options equal M00 (through `pool_fit` and an identity kernel).
  With b > 0 and an unpooled intercept, the prediction at x̄ᵢ equals ȳᵢ. The
  pooled intercept equals the kernel mean of the local means. The correction
  factor is checked directly. The legacy path reproduces the original smoke
  shard bit for bit.

| | original | corrected |
|---|---|---|
| MLL M00 / M01 / M10 / M11 | −7.4171 / −7.4560 / −7.3842 / −7.4114 | −7.4171 / −7.4552 / −7.3842 / −7.4095 |
| M01 − M00 | −0.0389 [−0.0442, −0.0338] | −0.0381 [−0.0442, −0.0324] |
| M11 − M01 | +0.0445 [+0.0381, +0.0506] | +0.0457 [+0.0393, +0.0518] |
| ±2 coverage M00 / M01 | 94.76% / 95.39% | 94.76% / 95.69% |
| M01 upper / lower tail | 2.47% / 2.14% | 2.28% / 2.03% |
| M01 nested choice | 5 mm, intercept pooled, 37/37 | 5 mm, intercept pooled, 37/37 |
| R3 / R4 | pool / no PCA | pool / no PCA (unchanged) |

R3 check, corrected run: |95.69 − 95.45| = 0.24 points, which is no worse than
M00's |94.76 − 95.45| = 0.69 points.

Additional corrected-run contrasts:
- M01u − M00 = −0.0372 [−0.0421, −0.0327].
- M01 − M01u = −0.0009 [−0.0036, +0.0019].
- M01 − M01nc = +0.0012 [−0.0003, +0.0025]. M01nc ±2 coverage is 95.45%; z SD is
  0.975 for M01nc and 0.961 for M01.
- In the corrected nonnested curve, the unpooled intercept no longer
  deteriorates with bandwidth (−7.4543 at 5 mm, versus −7.4552 pooled).

## R6 recheck with a sampling-noise reference (`smoothing_bias_v2/`)

By construction, M00 gives a node-level LOO mean z of about 0: OLS residuals
sum to zero, so z̄ captures only leverage and scale weighting. The
preregistered contrast Var(z̄_M01) − Var(z̄_M00) therefore compares M01 against
zero, not against noise. Even with no systematic bias, a pooled intercept
leaves each node's own sampling error ȳᵢ − μᵢ in z̄. That noise has variance
about 1/37 = 0.027 at a single depth, far above the 0.25/37 = 0.0068
threshold, so the variance arm of R6 fires on pure noise. The same applies to
M01u, whose z̄ is also about 0 by construction. This check cannot detect bias
in a model with an unpooled intercept. The preregistered text is unchanged,
and R6 had already triggered under the original rule.

Noise reference = mean over nodes of Var_participants(band-mean z) / n.
Expected |z̄| > 0.5 fraction = 2Φ(−0.5/√reference).

| band | M01 original: Var z̄ / noise / excess | corrected M01: Var z̄ / noise / excess (ratio) | corrected \|z̄\|>0.5: observed / noise-expected |
|---|---|---|---|
| outer  | 0.0376 / 0.0233 / 0.0144 | 0.0340 / 0.0226 / 0.0114 (1.50) | 1.15% / 0.09% |
| middle | 0.0379 / 0.0239 / 0.0140 | 0.0350 / 0.0232 / 0.0118 (1.51) | 1.69% / 0.10% |
| inner  | 0.0274 / 0.0244 / 0.0030 | 0.0255 / 0.0238 / 0.0017 (1.07) | 0.83% / 0.12% |
| all    | 0.0275 / 0.0175 / 0.0100 | 0.0251 / 0.0170 / 0.0081 (1.47) | 0.81% / 0.01% |

Centring reduced the excess only slightly. The corrected M01 retains the
folding pattern:
- Middle band: z̄ = −0.051 in the most-negative and +0.039 in the
  most-positive curvature quartile.
- Mask edge: ring 1 = +0.09 to +0.10, ring 2 = −0.02 to −0.05.
- The map still shows stripes along the central sulcus.

The residual bias therefore comes from smoothing the intercept (true local
mean variation at the gyral scale), not mainly from the uncentred combination.

### Large arrays kept on the cluster only (not in git)

- Corrected Task 4 nested-LOO shards (37 × ~9.9 MB npz; pointwise loss and z
  for M00, M01, M10, M11, M01u, M01nc, M11nc):
  `/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task4_log_corrected/shards/`
- Original Task 4 shards: `/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task4_log/shards/`

## Amendment A1 results: M01u (centred, unpooled intercept, no variance correction)

Main model after amendment A1 (PREREGISTRATION.md, 58e1fbc). Sources:
- `outputs/task4_log_a1/` (Slurm 370274/370275): own nested selection,
  `--implementation a1`.
- `outputs/a1_compare/`: cross-run paired bootstrap (seed 196, 10,000 draws;
  M00 verified identical across runs).

Nested choice: M01u 5 mm in 37/37 folds.

| model | MLL | ±2 coverage | upper / lower | z SD |
|---|---|---|---|---|
| M00 | −7.4171 | 94.76% | 2.71% / 2.53% | 1.012 |
| **M01u** (A1 main) | **−7.4555** | **95.44%** | **2.38% / 2.19%** | 0.976 |
| M01, no correction | −7.4564 | 95.45% | 2.42% / 2.14% | 0.975 |
| M01, corrected | −7.4552 | 95.69% | 2.28% / 2.03% | 0.961 |
| M01u, corrected | −7.4543 | 95.68% | 2.24% / 2.08% | 0.961 |

| contrast (all depths) | ΔMLL [95% CI] |
|---|---|
| M01u − M00 | −0.0384 [−0.0421, −0.0347] |
| M01u − M01 corrected | −0.0003 [−0.0032, +0.0029] |
| M01u − M01u corrected | −0.0011 [−0.0024, +0.0003] |
| M01u − M01 no correction | +0.0009 [−0.0019, +0.0037] |

By band, M01u − M01 (no correction) is −0.0013 (outer), −0.0001 (middle) and
**+0.0041 [+0.0021, +0.0061] (inner)**. In the inner band, M01u predicts
slightly worse than M01 (about 0.004). This is the cost of removing the
intercept-smoothing bias (内层 M01u 比 M01 差 0.004，这是去掉截距平滑偏差的代价). Per-band M01u − M00 is −0.036 / −0.039 / −0.041
(outer / middle / inner).

Shards: `/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task4_log_a1/shards/` (cluster only).

### Slope-smoothing bias check (`slope_bias.py`, Slurm 370312; report only)

For each node × depth band: the across-participant correlation of the band-mean
LOO z with thickness (shift-invariant, so equal to using thickness − x̄ᵢ), and
the mean z difference by sex. M00 values are about 0 by construction. The
noise reference permutes participants independently per node (seed 196);
analytically, SD(r) is about 1/√36 = 0.167.

| band | M01u SD r_thick | noise SD | var ratio | \|r\| > 2/√37: M01u / noise | M01u SD sex diff | noise SD | var ratio |
|---|---|---|---|---|---|---|---|
| outer  | 0.148 | 0.167 | 0.78 | 2.5% / 4.4% | 0.262 | 0.314 | 0.70 |
| middle | 0.153 | 0.168 | 0.83 | 3.2% / 4.8% | 0.273 | 0.327 | 0.69 |
| inner  | 0.157 | 0.169 | 0.87 | 3.6% / 4.7% | 0.269 | 0.322 | 0.70 |

The M01u spread lies below the noise reference. Pooled slopes still contain
the node's own estimate, which partly orthogonalises z to the local
covariates, so the permutation reference is an upper bound, not an exact
null.

**Conclusion: no slope-smoothing bias beyond noise was detected (the
permutation reference is an upper bound).** 结论：未检测到超出噪声的斜率平滑偏差
（置换参照为上界）。Stratum means are small relative to the spread:
- r_thick: |mean| ≤ 0.026 in curvature quartiles and mask rings.
- sex difference: at most +0.04 (most-positive curvature quartile) and +0.06
  (ring 2), against a node SD of about 0.27.

The maps show unstructured, salt-and-pepper variation, with no central
sulcus stripes.

## Task 5: learning curve in older controls (`task5.py`)

Older CN (n = 156), log MD ~ age + sex + thickness, centred per node.
- Outer: the shared age- and sex-stratified five folds (seed 196) are the fixed
  test sets.
- Training sets: subsamples of n_train ∈ {37, 60, 100} (20 repeats, fixed
  seeds) plus the full training folds (one fit per fold). That is 305 units,
  run as a Slurm array.
- M00 is compared with M01u-type pooling (amendment A1).

**Inner selection uses 5-fold CV, not LOO.** Within each training set, the M01u
bandwidth (grid {0, 3, 5, 8, 12, 16, 24} mm, intercept unpooled, no variance
correction) is chosen by an inner five-fold CV (fixed seed per unit). R5 only
requires nested cross-validation, so this satisfies the rule. Each inner
training set is about 80% of its outer training set, so the proportion is the
same at every sample size. Inner LOO would cost about 25 times more at
n ≈ 125. Task 6 Z-layer scoring uses the same inner five-fold selection.

For each sample size and repeat, ΔMLL = M01u − M00 is the mean over the 156
older controls, each scored once as a test participant.
- Learning curve: median and 2.5–97.5% quantiles over the 20 repeats.
- Full training folds: paired participant bootstrap 95% CI (seed 196,
  10,000 draws). This feeds R5.

### Task 5 results (Slurm 370313 array, 305 units; summary rerun for figure layout)

ΔMLL = M01u − M00 (negative favours pooling).
- n = 37 / 60 / 100: median [2.5%, 97.5%] over 20 repeats.
- Full training folds (n = 124–125): bootstrap 95% CI.

| n_train | all depths | outer | middle | inner |
|---|---|---|---|---|
| 37  | −0.0476 [−0.0516, −0.0441] | −0.0445 [−0.0492, −0.0414] | −0.0474 [−0.0518, −0.0439] | −0.0506 [−0.0544, −0.0470] |
| 60  | −0.0287 [−0.0298, −0.0279] | −0.0264 [−0.0275, −0.0255] | −0.0286 [−0.0297, −0.0277] | −0.0311 [−0.0323, −0.0303] |
| 100 | −0.0153 [−0.0156, −0.0151] | −0.0139 [−0.0143, −0.0136] | −0.0150 [−0.0153, −0.0147] | −0.0170 [−0.0172, −0.0168] |
| full | **−0.0112 [−0.0125, −0.0100]** | −0.0102 [−0.0114, −0.0091] | −0.0109 [−0.0122, −0.0095] | −0.0126 [−0.0140, −0.0113] |

Selected bandwidth (inner 5-fold CV), counted over fold × repeat fits:

| n_train | 0 | 3 | 5 | 8 | ≥ 12 mm |
|---|---|---|---|---|---|
| 37 (100 fits) | 0 | 0 | 24 | 76 | 0 |
| 60 (100) | 0 | 0 | 100 | 0 | 0 |
| 100 (100) | 0 | 0 | 100 | 0 | 0 |
| full (5) | 0 | 0 | 5 | 0 | 0 |

**R5: pooling is adopted for the Z layer** (CI entirely below 0 at the largest
training size). Bandwidth is chosen within each training set by inner
five-fold CV.

The benefit of pooling shrinks with sample size but remains at n ≈ 125. The
selected bandwidth falls from mostly 8 mm at n = 37 to 5 mm at n ≥ 60, the
direction predicted by a bias–variance interpretation. The decrease stops at
5 mm. At full training, the test-set MLL for 3 mm and 5 mm is equal to four
decimals (−7.3325), and 3 mm was never selected. On ico4 (node spacing about
4.2 mm), 3 mm gives the nearest neighbour a weight of only about 0.37, so 5 mm
is close to the smallest effective pooling. A further decrease cannot be
resolved on this grid.

Shards: `/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task5/shards/` (305 npz, cluster only).

## Task 6: final T and Z layers (`task6.py`; Slurm 370620/370621/370622, rosters rerun 370628/370629)

**T layer (young reference, n = 37).**
- Model: log MD ~ sex + thickness, centred per node, bandwidth 5 mm, no
  variance correction. 5 mm was chosen in 37/37 nested folds and by
  full-sample LOO (M01u −7.45546, M01 −7.45637).
- **M01u** (main) and **M01** (intercept pooled, R6) are both generated.
- Targets (156 older CN, 18 MCI, 6 AD) use the predictive t formula. Young CN
  carry their nested-LOO T (from `task4_log_a1`).
- In older CN, the M01 − M01u band-mean-T difference map equals the young LOO
  z̄ difference exactly (r = 1.000, slope 1.00). The models differ only in the
  intercept, so the R6 intercept-smoothing offset passes unchanged into T. Its
  node SD (0.16–0.19) matches the spread of the mean-T maps themselves
  (0.17–0.21).

**Z layer (older CN, R5: pooled).**
- Model: log MD ~ age + sex + thickness, centred, M01u-type pooling, bandwidth
  chosen by inner five-fold CV (Task 5 seeds).
- Older CN are scored out of fold (shared stratified five folds); patients are
  scored by the fit to all 156.
- Selected bandwidths: 5 mm in all five folds. The full-156 fit chose 3 mm,
  essentially a tie (inner MLL −7.3335 at 3 mm vs −7.3334 at 5 mm).
- Empirical thresholds are the 2.275th and 97.725th percentiles of older-CN
  OOF Z over all positions (`empirical_thresholds.csv`).

**Formats.**
- Arrays are participant × node × depth float32: `t_layer/target_t_{M01u,M01}.npy`
  (180), `young_loo_t_*.npy` (37) and `z_layer/z_M01u.npy` (180).
- Metadata: `participants.csv` (rows) and `positions.csv` (node × depth).
- Burden tables use the Figure 7 column set at |z| > 2, plus empirical-threshold
  versions for Z.

**Figure 7 smoke test** (`fig7_smoke.py` → `task6/fig7_smoke.json`): column
check passes; the flow check fails. The unmodified Figure 7 entry points
validate the frozen fixed-fold-1 cohort before any computation:
- `analyze_figure7.py`: N = 111, Normal = `fold1_heldout_cn`.
- `analyze_figure7b_depth_bands.py`: N = 111 total rows, 333 band rows,
  N = 109 with complete cognition.

The Task 6 cohort is 156 OOF CN + 18 MCI + 6 AD. Both scripts stopped at
these checks; no statistic was computed or read.

Large arrays (cluster only): `/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task6/t_layer/*.npy`, `/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task6/z_layer/z_M01u.npy`,
`/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task6/z_layer/shards/`.
