# S3-8 baseline-method comparison: results

Record: `PLAN.md` (642d6f4; revision 1, section 7, 4d0fb9f). Estimator: original R6 rule (S3-6 Not sensitive).
Reuse checks (O1, O2, B2a, B6, B4 vs stored OOF): max |prediction difference| < 1e-12 in all 20 repeats.

## Family R1–I2 (one-sided superiority, Holm over six)

| ID | Comparison | ΔR² diff [95% CI] | Holm p | k = 50 diff [95% CI] | Judgement |
|---|---|---|---|---|---|
| R1 | DK profile (column) − DK mean MD (volumetric) | +0.056 [-0.007, +0.115] | 0.1608 | +0.058 [+0.002, +0.112] | No detectable difference |
| R2 | DK profile (column) − DK thickness | +0.065 [-0.045, +0.172] | 0.2364 | +0.080 [-0.025, +0.183] | No detectable difference |
| N1 | Column profile − vol2surf 0.5, nodes | +0.068 [+0.024, +0.112] | 0.0108 | +0.073 [+0.037, +0.108] | More information |
| N2 | Column profile − Node thickness | +0.036 [-0.045, +0.121] | 0.2364 | +0.050 [-0.033, +0.134] | No detectable difference |
| I1 | DK thickness + DK profile − DK thickness | +0.097 [+0.005, +0.188] | 0.0965 | +0.110 [+0.021, +0.199] | No detectable difference |
| I2 | Node thickness + column profile − Node thickness | +0.052 [-0.021, +0.129] | 0.2277 | +0.062 [-0.015, +0.142] | No detectable difference |

## Descriptive (two-sided bootstrap p, not in the family)

| ID | Comparison | ΔR² diff [95% CI] | p | k = 50 diff |
|---|---|---|---|---|
| D1 | Column profile − vol2surf 21-depth profile | +0.014 [-0.008, +0.038] | 0.2426 | +0.012 |
| D2 | DK mean MD (column) − DK mean MD (volumetric) | -0.011 [-0.052, +0.029] | 0.6037 | -0.013 |
| D3 | DK thickness + volumetric MD − DK thickness | +0.072 [+0.013, +0.134] | 0.0199 | +0.064 |
| D4 | DK profile (column) − vol2surf 0.5, DK mean | +0.162 [+0.077, +0.238] | 0.0006 | +0.154 |

## Representations (ΔR² main / k = 50 / k = 20)

| Layer | Representation | Features | Main [95% CI] | k = 50 | k = 20 | α at boundary (main) |
|---|---|---|---|---|---|---|
| region | B7 DK thickness + DK profile | 1496 | 0.557 [0.450, 0.651] | 0.557 | 0.524 | 0.00 |
| region | B5 DK thickness + volumetric MD | 136 | 0.532 [0.437, 0.623] | 0.511 | 0.525 | 0.00 |
| region | B6 DK profile (column) | 1428 | 0.525 [0.409, 0.626] | 0.527 | 0.510 | 0.00 |
| region | B2b DK mean MD (volumetric) | 68 | 0.469 [0.364, 0.569] | 0.469 | 0.479 | 0.00 |
| region | B1a DK thickness | 68 | 0.460 [0.355, 0.556] | 0.447 | 0.442 | 0.00 |
| region | B2a DK mean MD (column) | 68 | 0.458 [0.354, 0.557] | 0.456 | 0.422 | 0.00 |
| region | B3b vol2surf 0.5, DK mean | 68 | 0.363 [0.263, 0.456] | 0.373 | 0.389 | 0.00 |
| node | O3 Node thickness + column profile | 103114 | 0.576 [0.500, 0.654] | 0.554 | 0.529 | 1.00 |
| node | O2 Column profile PCA-3 | 14061 | 0.561 [0.482, 0.643] | nan | nan | 1.00 |
| node | O1 Column profile | 98427 | 0.560 [0.482, 0.641] | 0.541 | 0.517 | 1.00 |
| node | B4 vol2surf 21-depth profile | 98427 | 0.546 [0.470, 0.625] | 0.529 | 0.510 | 1.00 |
| node | B1b Node thickness | 4687 | 0.524 [0.444, 0.601] | 0.491 | 0.453 | 1.00 |
| node | B3a vol2surf 0.5, nodes | 4687 | 0.492 [0.420, 0.564] | 0.468 | 0.424 | 1.00 |

Files: `baseline_comparison.csv`, `baseline_contrasts.csv`, `subject_mean_losses.csv`, `representation_metrics.csv`, `FigS_baseline_methods.pdf/png`.
