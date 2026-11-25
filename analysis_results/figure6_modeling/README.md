# Figure 6 modeling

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
