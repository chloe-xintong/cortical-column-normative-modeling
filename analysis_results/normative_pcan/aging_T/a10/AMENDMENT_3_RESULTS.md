# A10 amendment 3 results: 1,000 vs 10,000 rotations (post hoc, higher resolution)

Source: `amendment3_spin10k.csv` (`scripts/run_amendment3.py`). The prespecified conclusions rest on the 1,000-rotation
p and q. The 10,000-rotation columns are a post hoc, higher-resolution check (PLAN.md amendment 3, ed40da0 + 66e41cd);
they were re-run only where the 1,000-rotation p was < 0.01, and "—" means the test was not re-run. q (10,000) is BH over the
full family, using the 10,000-rotation p for re-run tests and the original p for all others. MS = between-class mean
square (omnibus statistic). Sorted by the 1,000-rotation p.

## Primary family (64 tests; Step 2 young baseline + Step 3 ageing)

| Step | Level | Outcome | Test | Estimate (metric) | p (1,000) | q (1,000) | p (10,000) | q (10,000) |
|---|---|---|---|---|---|---|---|---|
| step 2 | node | depth_contrast | mesulam omnibus | 1.076 (MS) | 0.000999 | 0.064 | 0.0002 | 0.0096 |
| step 2 | dk | depth_contrast | mesulam omnibus | 0.031 (MS) | 0.003 | 0.096 | 0.0003 | 0.0096 |
| step 2 | dk | fig3_gradient | mesulam omnibus | 2.61e-07 (MS) | 0.00899 | 0.160 | 0.0024 | 0.051 |
| step 3 | dk | pc2_delta | layer IV partial ρ | 0.508 (ρ) | 0.00999 | 0.160 | 0.0059 | 0.094 |
| step 2 | node | depth_contrast | layer IV ρ | 0.173 (ρ) | 0.025 | 0.249 | — | 0.249 |
| step 3 | node | pc3_delta | layer IV ρ | -0.124 (ρ) | 0.027 | 0.249 | — | 0.249 |
| step 3 | dk | pc3_delta | economo omnibus | 0.049 (MS) | 0.032 | 0.249 | — | 0.249 |
| step 2 | dk | depth_contrast | layer IV ρ | 0.511 (ρ) | 0.034 | 0.249 | — | 0.249 |
| step 3 | node | pc3_delta | economo omnibus | 1.492 (MS) | 0.035 | 0.249 | — | 0.249 |
| step 2 | node | fig3_gradient | mesulam omnibus | 8.29e-06 (MS) | 0.044 | 0.281 | — | 0.281 |
| step 3 | dk | r9_a_slope | economo omnibus | 0.000203 (MS) | 0.052 | 0.302 | — | 0.302 |
| step 3 | dk | pc3_delta | layer IV partial ρ | -0.275 (ρ) | 0.073 | 0.316 | — | 0.316 |
| step 2 | dk | depth_contrast | layer IV partial ρ | 0.338 (ρ) | 0.077 | 0.316 | — | 0.316 |
| step 3 | dk | pc1_delta | economo omnibus | 0.034 (MS) | 0.078 | 0.316 | — | 0.316 |
| step 3 | node | pc3_delta | layer IV partial ρ | -0.073 (ρ) | 0.079 | 0.316 | — | 0.316 |
| step 3 | dk | pc3_delta | layer IV ρ | -0.300 (ρ) | 0.083 | 0.316 | — | 0.316 |
| step 3 | dk | r9_a_slope | mesulam omnibus | 0.0002 (MS) | 0.093 | 0.316 | — | 0.316 |
| step 2 | node | fig3_boundaries_middle | layer IV ρ | -0.132 (ρ) | 0.095 | 0.316 | — | 0.316 |
| step 2 | dk | fig3_gradient | layer IV ρ | -0.418 (ρ) | 0.096 | 0.316 | — | 0.316 |
| step 2 | node | fig3_boundaries_middle | economo omnibus | 7.16e-07 (MS) | 0.099 | 0.316 | — | 0.316 |
| step 3 | dk | r9_b_slope | economo omnibus | 0.0001 (MS) | 0.118 | 0.354 | — | 0.354 |
| step 3 | dk | pc2_delta | mesulam omnibus | 0.050 (MS) | 0.130 | 0.354 | — | 0.354 |
| step 2 | node | depth_contrast | layer IV partial ρ | 0.081 (ρ) | 0.131 | 0.354 | — | 0.354 |
| step 3 | dk | r9_a_slope | layer IV ρ | 0.327 (ρ) | 0.133 | 0.354 | — | 0.354 |
| step 3 | node | pc3_delta | mesulam omnibus | 1.566 (MS) | 0.151 | 0.386 | — | 0.386 |
| step 3 | dk | r9_b_slope | layer IV partial ρ | 0.285 (ρ) | 0.162 | 0.398 | — | 0.398 |
| step 3 | dk | r9_a_slope | layer IV partial ρ | 0.282 (ρ) | 0.199 | 0.471 | — | 0.471 |
| step 2 | dk | fig3_gradient | layer IV partial ρ | -0.255 (ρ) | 0.213 | 0.486 | — | 0.486 |
| step 3 | node | pc2_delta | layer IV partial ρ | 0.094 (ρ) | 0.243 | 0.536 | — | 0.536 |
| step 3 | dk | pc2_delta | layer IV ρ | 0.306 (ρ) | 0.260 | 0.554 | — | 0.554 |
| step 3 | dk | r9_b_slope | layer IV ρ | 0.232 (ρ) | 0.296 | 0.610 | — | 0.610 |
| step 2 | node | fig3_gradient | layer IV ρ | -0.111 (ρ) | 0.307 | 0.613 | — | 0.613 |
| step 3 | dk | r9_b_slope | mesulam omnibus | 1.86e-05 (MS) | 0.339 | 0.647 | — | 0.647 |
| step 2 | dk | fig3_boundaries_middle | layer IV ρ | -0.291 (ρ) | 0.344 | 0.647 | — | 0.647 |
| step 3 | node | r9_a_slope | mesulam omnibus | 0.00729 (MS) | 0.410 | 0.735 | — | 0.735 |
| step 3 | dk | pc1_delta | layer IV partial ρ | -0.156 (ρ) | 0.414 | 0.735 | — | 0.735 |
| step 3 | node | pc1_delta | economo omnibus | 1.671 (MS) | 0.451 | 0.779 | — | 0.779 |
| step 3 | node | r9_a_slope | layer IV partial ρ | 0.024 (ρ) | 0.540 | 0.829 | — | 0.829 |
| step 2 | node | fig3_gradient | layer IV partial ρ | -0.051 (ρ) | 0.546 | 0.829 | — | 0.829 |
| step 2 | dk | fig3_boundaries_middle | economo omnibus | 9.7e-09 (MS) | 0.551 | 0.829 | — | 0.829 |
| step 3 | node | r9_a_slope | layer IV ρ | 0.028 (ρ) | 0.551 | 0.829 | — | 0.829 |
| step 2 | node | depth_contrast | economo omnibus | 0.272 (MS) | 0.559 | 0.829 | — | 0.829 |
| step 3 | dk | pc3_delta | mesulam omnibus | 0.027 (MS) | 0.566 | 0.829 | — | 0.829 |
| step 2 | dk | fig3_boundaries_middle | layer IV partial ρ | -0.185 (ρ) | 0.599 | 0.829 | — | 0.829 |
| step 3 | node | pc2_delta | mesulam omnibus | 2.537 (MS) | 0.603 | 0.829 | — | 0.829 |
| step 3 | node | r9_a_slope | economo omnibus | 0.00434 (MS) | 0.619 | 0.829 | — | 0.829 |
| step 3 | node | r9_b_slope | mesulam omnibus | 0.00172 (MS) | 0.631 | 0.829 | — | 0.829 |
| step 3 | dk | pc1_delta | mesulam omnibus | 0.00931 (MS) | 0.632 | 0.829 | — | 0.829 |
| step 3 | dk | pc1_delta | layer IV ρ | -0.088 (ρ) | 0.641 | 0.829 | — | 0.829 |
| step 2 | dk | depth_contrast | economo omnibus | 0.00794 (MS) | 0.658 | 0.829 | — | 0.829 |
| step 2 | node | fig3_boundaries_middle | layer IV partial ρ | -0.053 (ρ) | 0.660 | 0.829 | — | 0.829 |
| step 2 | node | fig3_gradient | economo omnibus | 3.12e-06 (MS) | 0.732 | 0.901 | — | 0.901 |
| step 2 | dk | fig3_boundaries_middle | mesulam omnibus | 9.84e-09 (MS) | 0.779 | 0.916 | — | 0.916 |
| step 3 | node | r9_b_slope | layer IV ρ | 0.015 (ρ) | 0.794 | 0.916 | — | 0.916 |
| step 3 | dk | pc2_delta | economo omnibus | 0.029 (MS) | 0.811 | 0.916 | — | 0.916 |
| step 3 | node | pc2_delta | economo omnibus | 1.683 (MS) | 0.817 | 0.916 | — | 0.916 |
| step 3 | node | pc1_delta | layer IV ρ | -0.016 (ρ) | 0.818 | 0.916 | — | 0.916 |
| step 3 | node | pc1_delta | mesulam omnibus | 1.043 (MS) | 0.830 | 0.916 | — | 0.916 |
| step 2 | dk | fig3_gradient | economo omnibus | 5.76e-08 (MS) | 0.871 | 0.945 | — | 0.945 |
| step 3 | node | r9_b_slope | layer IV partial ρ | 0.00594 (ρ) | 0.918 | 0.964 | — | 0.964 |
| step 3 | node | pc1_delta | layer IV partial ρ | 0.00409 (ρ) | 0.947 | 0.964 | — | 0.964 |
| step 2 | node | fig3_boundaries_middle | mesulam omnibus | 4.07e-07 (MS) | 0.949 | 0.964 | — | 0.964 |
| step 3 | node | r9_b_slope | economo omnibus | 0.00232 (MS) | 0.949 | 0.964 | — | 0.964 |
| step 3 | node | pc2_delta | layer IV ρ | -0.00534 (ρ) | 0.964 | 0.964 | — | 0.964 |

## Sensitivity family (152 tests; Amendment 2, post hoc: S1 thickness residualised, S2 20–40/60–80% bands, S3 observed − simulated)

| Sens. | Level | Outcome | Test | Estimate (metric) | p (1,000) | q (1,000) | p (10,000) | q (10,000) |
|---|---|---|---|---|---|---|---|---|
| S3 | node | fig3_boundaries_middle | mesulam omnibus | 1.42e-06 (MS) | 0.000999 | 0.076 | 0.0001 | 0.0076 |
| S2 | node | depth_contrast | mesulam omnibus | 0.855 (MS) | 0.000999 | 0.076 | 0.0001 | 0.0076 |
| S3 | node | fig3_gradient | layer IV ρ | -0.274 (ρ) | 0.003 | 0.076 | 0.0046 | 0.090 |
| S3 | node | depth_contrast | layer IV ρ | 0.281 (ρ) | 0.003 | 0.076 | 0.0036 | 0.090 |
| S2 | dk | depth_contrast | mesulam omnibus | 0.025 (MS) | 0.003 | 0.076 | 0.0003 | 0.011 |
| S3 | dk | fig3_boundaries_middle | mesulam omnibus | 3.43e-08 (MS) | 0.003 | 0.076 | 0.0003 | 0.011 |
| S3 | dk | depth_contrast | mesulam omnibus | 0.099 (MS) | 0.00599 | 0.114 | 0.0028 | 0.085 |
| S3 | node | depth_contrast | layer IV partial ρ | 0.205 (ρ) | 0.00599 | 0.114 | 0.005 | 0.090 |
| S3 | node | fig3_gradient | layer IV partial ρ | -0.207 (ρ) | 0.00799 | 0.135 | 0.0057 | 0.090 |
| S3 | node | depth_contrast | mesulam omnibus | 3.016 (MS) | 0.00899 | 0.137 | 0.0059 | 0.090 |
| S1 | dk | depth_contrast | mesulam omnibus | 0.00888 (MS) | 0.013 | 0.179 | — | 0.179 |
| S3 | node | fig3_boundaries_middle | layer IV ρ | -0.148 (ρ) | 0.016 | 0.202 | — | 0.202 |
| S1 | node | depth_contrast | mesulam omnibus | 0.433 (MS) | 0.019 | 0.206 | — | 0.206 |
| S3 | dk | depth_contrast | layer IV partial ρ | 0.511 (ρ) | 0.019 | 0.206 | — | 0.206 |
| S2 | node | depth_contrast | layer IV ρ | 0.174 (ρ) | 0.023 | 0.221 | — | 0.221 |
| S1 | node | pc3_delta | layer IV ρ | -0.124 (ρ) | 0.027 | 0.221 | — | 0.221 |
| S3 | dk | pc1_delta | mesulam omnibus | 0.325 (MS) | 0.028 | 0.221 | — | 0.221 |
| S3 | dk | fig3_gradient | mesulam omnibus | 7.55e-07 (MS) | 0.029 | 0.221 | — | 0.221 |
| S3 | dk | fig3_gradient | layer IV partial ρ | -0.490 (ρ) | 0.031 | 0.221 | — | 0.221 |
| S2 | dk | depth_contrast | layer IV ρ | 0.514 (ρ) | 0.031 | 0.221 | — | 0.221 |
| S3 | dk | depth_contrast | layer IV ρ | 0.598 (ρ) | 0.032 | 0.221 | — | 0.221 |
| S3 | node | fig3_gradient | mesulam omnibus | 2.16e-05 (MS) | 0.034 | 0.221 | — | 0.221 |
| S1 | dk | pc3_delta | economo omnibus | 0.049 (MS) | 0.035 | 0.221 | — | 0.221 |
| S1 | node | pc3_delta | economo omnibus | 1.492 (MS) | 0.035 | 0.221 | — | 0.221 |
| S1 | node | pc3_delta | layer IV partial ρ | -0.106 (ρ) | 0.046 | 0.253 | — | 0.253 |
| S2 | dk | depth_contrast | layer IV partial ρ | 0.381 (ρ) | 0.046 | 0.253 | — | 0.253 |
| S2 | dk | r9_a_slope | economo omnibus | 0.000167 (MS) | 0.047 | 0.253 | — | 0.253 |
| S1 | dk | fig3_gradient | mesulam omnibus | 1.07e-07 (MS) | 0.049 | 0.253 | — | 0.253 |
| S3 | dk | r9_b_slope | mesulam omnibus | 0.000135 (MS) | 0.049 | 0.253 | — | 0.253 |
| S3 | node | pc1_delta | mesulam omnibus | 13.925 (MS) | 0.051 | 0.253 | — | 0.253 |
| S1 | dk | r9_a_slope | economo omnibus | 0.00018 (MS) | 0.052 | 0.253 | — | 0.253 |
| S3 | dk | fig3_gradient | layer IV ρ | -0.566 (ρ) | 0.054 | 0.253 | — | 0.253 |
| S3 | node | pc3_delta | economo omnibus | 0.581 (MS) | 0.055 | 0.253 | — | 0.253 |
| S3 | dk | r9_a_slope | economo omnibus | 0.000524 (MS) | 0.066 | 0.295 | — | 0.295 |
| S2 | node | depth_contrast | layer IV partial ρ | 0.098 (ρ) | 0.075 | 0.321 | — | 0.321 |
| S3 | dk | fig3_boundaries_middle | layer IV ρ | -0.334 (ρ) | 0.076 | 0.321 | — | 0.321 |
| S1 | dk | pc2_delta | layer IV partial ρ | 0.407 (ρ) | 0.079 | 0.324 | — | 0.324 |
| S3 | dk | r9_b_slope | layer IV ρ | 0.310 (ρ) | 0.085 | 0.327 | — | 0.327 |
| S1 | dk | pc3_delta | layer IV partial ρ | -0.262 (ρ) | 0.087 | 0.327 | — | 0.327 |
| S3 | node | r9_b_slope | mesulam omnibus | 0.00658 (MS) | 0.088 | 0.327 | — | 0.327 |
| S1 | dk | pc1_delta | economo omnibus | 0.030 (MS) | 0.090 | 0.327 | — | 0.327 |
| S1 | node | fig3_gradient | mesulam omnibus | 6.33e-06 (MS) | 0.094 | 0.327 | — | 0.327 |
| S2 | dk | r9_a_slope | mesulam omnibus | 0.000161 (MS) | 0.095 | 0.327 | — | 0.327 |
| S1 | dk | pc2_delta | layer IV ρ | 0.398 (ρ) | 0.097 | 0.327 | — | 0.327 |
| S3 | node | fig3_boundaries_middle | layer IV partial ρ | -0.072 (ρ) | 0.097 | 0.327 | — | 0.327 |
| S3 | dk | pc1_delta | layer IV ρ | -0.481 (ρ) | 0.106 | 0.350 | — | 0.350 |
| S1 | dk | pc2_delta | mesulam omnibus | 0.048 (MS) | 0.112 | 0.361 | — | 0.361 |
| S1 | dk | r9_b_slope | economo omnibus | 0.0001 (MS) | 0.114 | 0.361 | — | 0.361 |
| S2 | dk | r9_b_slope | economo omnibus | 8.15e-05 (MS) | 0.117 | 0.363 | — | 0.363 |
| S2 | dk | r9_a_slope | layer IV ρ | 0.332 (ρ) | 0.128 | 0.389 | — | 0.389 |
| S3 | dk | r9_b_slope | economo omnibus | 9.12e-05 (MS) | 0.147 | 0.436 | — | 0.436 |
| S1 | node | pc3_delta | mesulam omnibus | 1.564 (MS) | 0.151 | 0.436 | — | 0.436 |
| S3 | dk | pc1_delta | layer IV partial ρ | -0.353 (ρ) | 0.154 | 0.436 | — | 0.436 |
| S3 | dk | pc3_delta | economo omnibus | 0.017 (MS) | 0.155 | 0.436 | — | 0.436 |
| S3 | dk | r9_b_slope | layer IV partial ρ | 0.260 (ρ) | 0.163 | 0.450 | — | 0.450 |
| S1 | node | depth_contrast | layer IV partial ρ | 0.090 (ρ) | 0.168 | 0.450 | — | 0.450 |
| S1 | node | depth_contrast | layer IV ρ | 0.089 (ρ) | 0.171 | 0.450 | — | 0.450 |
| S2 | dk | r9_b_slope | layer IV partial ρ | 0.281 (ρ) | 0.172 | 0.450 | — | 0.450 |
| S3 | node | pc1_delta | layer IV ρ | -0.183 (ρ) | 0.180 | 0.463 | — | 0.463 |
| S1 | dk | r9_b_slope | layer IV partial ρ | 0.251 (ρ) | 0.195 | 0.488 | — | 0.488 |
| S2 | dk | r9_a_slope | layer IV partial ρ | 0.287 (ρ) | 0.196 | 0.488 | — | 0.488 |
| S3 | dk | r9_a_slope | layer IV partial ρ | 0.276 (ρ) | 0.206 | 0.505 | — | 0.505 |
| S1 | dk | pc3_delta | layer IV ρ | -0.223 (ρ) | 0.210 | 0.506 | — | 0.506 |
| S3 | dk | r9_a_slope | mesulam omnibus | 7.25e-05 (MS) | 0.220 | 0.522 | — | 0.522 |
| S3 | node | pc2_delta | economo omnibus | 0.291 (MS) | 0.232 | 0.542 | — | 0.542 |
| S1 | dk | depth_contrast | layer IV partial ρ | 0.240 (ρ) | 0.258 | 0.594 | — | 0.594 |
| S3 | dk | pc2_delta | layer IV partial ρ | 0.160 (ρ) | 0.287 | 0.638 | — | 0.638 |
| S1 | dk | depth_contrast | layer IV ρ | 0.239 (ρ) | 0.290 | 0.638 | — | 0.638 |
| S3 | dk | fig3_boundaries_middle | layer IV partial ρ | -0.204 (ρ) | 0.293 | 0.638 | — | 0.638 |
| S3 | node | pc1_delta | layer IV partial ρ | -0.110 (ρ) | 0.295 | 0.638 | — | 0.638 |
| S1 | dk | r9_b_slope | mesulam omnibus | 1.6e-05 (MS) | 0.306 | 0.638 | — | 0.638 |
| S1 | node | r9_b_slope | mesulam omnibus | 0.000706 (MS) | 0.308 | 0.638 | — | 0.638 |
| S1 | dk | r9_a_slope | layer IV partial ρ | 0.226 (ρ) | 0.309 | 0.638 | — | 0.638 |
| S2 | dk | r9_b_slope | layer IV ρ | 0.229 (ρ) | 0.311 | 0.638 | — | 0.638 |
| S1 | dk | r9_a_slope | layer IV ρ | 0.222 (ρ) | 0.319 | 0.646 | — | 0.646 |
| S2 | dk | r9_b_slope | mesulam omnibus | 1.43e-05 (MS) | 0.327 | 0.653 | — | 0.653 |
| S1 | dk | r9_b_slope | layer IV ρ | 0.218 (ρ) | 0.334 | 0.659 | — | 0.659 |
| S1 | dk | pc1_delta | layer IV ρ | -0.165 (ρ) | 0.346 | 0.674 | — | 0.674 |
| S1 | dk | pc1_delta | layer IV partial ρ | -0.168 (ρ) | 0.373 | 0.717 | — | 0.717 |
| S2 | node | r9_a_slope | mesulam omnibus | 0.00594 (MS) | 0.386 | 0.733 | — | 0.733 |
| S3 | node | depth_contrast | economo omnibus | 1.105 (MS) | 0.404 | 0.757 | — | 0.757 |
| S3 | node | r9_b_slope | layer IV ρ | 0.040 (ρ) | 0.416 | 0.770 | — | 0.770 |
| S1 | node | fig3_gradient | layer IV ρ | -0.084 (ρ) | 0.426 | 0.779 | — | 0.779 |
| S3 | node | fig3_gradient | economo omnibus | 9.17e-06 (MS) | 0.450 | 0.813 | — | 0.813 |
| S1 | node | fig3_gradient | layer IV partial ρ | -0.078 (ρ) | 0.465 | 0.831 | — | 0.831 |
| S3 | dk | fig3_gradient | economo omnibus | 3.68e-07 (MS) | 0.475 | 0.839 | — | 0.839 |
| S3 | dk | depth_contrast | economo omnibus | 0.039 (MS) | 0.513 | 0.847 | — | 0.847 |
| S2 | node | r9_a_slope | layer IV ρ | 0.030 (ρ) | 0.513 | 0.847 | — | 0.847 |
| S2 | node | r9_a_slope | layer IV partial ρ | 0.025 (ρ) | 0.513 | 0.847 | — | 0.847 |
| S3 | dk | pc3_delta | mesulam omnibus | 0.00442 (MS) | 0.520 | 0.847 | — | 0.847 |
| S1 | node | fig3_boundaries_middle | economo omnibus | 4.39e-07 (MS) | 0.532 | 0.847 | — | 0.847 |
| S1 | node | pc2_delta | layer IV partial ρ | 0.067 (ρ) | 0.543 | 0.847 | — | 0.847 |
| S1 | node | pc1_delta | economo omnibus | 1.679 (MS) | 0.544 | 0.847 | — | 0.847 |
| S2 | node | depth_contrast | economo omnibus | 0.215 (MS) | 0.551 | 0.847 | — | 0.847 |
| S3 | node | r9_a_slope | layer IV ρ | -0.047 (ρ) | 0.552 | 0.847 | — | 0.847 |
| S1 | node | pc2_delta | mesulam omnibus | 2.394 (MS) | 0.569 | 0.847 | — | 0.847 |
| S3 | node | pc3_delta | layer IV partial ρ | -0.024 (ρ) | 0.571 | 0.847 | — | 0.847 |
| S1 | dk | fig3_gradient | layer IV partial ρ | -0.152 (ρ) | 0.571 | 0.847 | — | 0.847 |
| S1 | dk | fig3_boundaries_middle | layer IV partial ρ | -0.194 (ρ) | 0.571 | 0.847 | — | 0.847 |
| S2 | node | r9_a_slope | economo omnibus | 0.00356 (MS) | 0.574 | 0.847 | — | 0.847 |
| S3 | dk | pc2_delta | economo omnibus | 0.00982 (MS) | 0.576 | 0.847 | — | 0.847 |
| S1 | node | pc1_delta | layer IV ρ | -0.042 (ρ) | 0.577 | 0.847 | — | 0.847 |
| S1 | dk | fig3_gradient | layer IV ρ | -0.151 (ρ) | 0.591 | 0.847 | — | 0.847 |
| S3 | node | r9_b_slope | layer IV partial ρ | 0.023 (ρ) | 0.599 | 0.847 | — | 0.847 |
| S1 | dk | fig3_gradient | economo omnibus | 2.79e-08 (MS) | 0.612 | 0.847 | — | 0.847 |
| S1 | dk | fig3_boundaries_middle | layer IV ρ | -0.172 (ρ) | 0.617 | 0.847 | — | 0.847 |
| S3 | node | pc3_delta | mesulam omnibus | 0.158 (MS) | 0.620 | 0.847 | — | 0.847 |
| S2 | dk | depth_contrast | economo omnibus | 0.00637 (MS) | 0.623 | 0.847 | — | 0.847 |
| S3 | node | fig3_boundaries_middle | economo omnibus | 2.31e-07 (MS) | 0.624 | 0.847 | — | 0.847 |
| S3 | dk | pc2_delta | layer IV ρ | 0.081 (ρ) | 0.633 | 0.847 | — | 0.847 |
| S2 | node | r9_b_slope | mesulam omnibus | 0.00138 (MS) | 0.633 | 0.847 | — | 0.847 |
| S3 | node | r9_a_slope | economo omnibus | 0.012 (MS) | 0.634 | 0.847 | — | 0.847 |
| S1 | node | pc2_delta | economo omnibus | 1.699 (MS) | 0.634 | 0.847 | — | 0.847 |
| S1 | dk | r9_a_slope | mesulam omnibus | 0.00011 (MS) | 0.635 | 0.847 | — | 0.847 |
| S1 | node | pc2_delta | layer IV ρ | 0.044 (ρ) | 0.673 | 0.882 | — | 0.882 |
| S3 | node | pc2_delta | layer IV ρ | -0.038 (ρ) | 0.682 | 0.882 | — | 0.882 |
| S3 | node | pc3_delta | layer IV ρ | -0.022 (ρ) | 0.683 | 0.882 | — | 0.882 |
| S1 | node | fig3_gradient | economo omnibus | 2.83e-06 (MS) | 0.688 | 0.882 | — | 0.882 |
| S1 | dk | pc3_delta | mesulam omnibus | 0.013 (MS) | 0.691 | 0.882 | — | 0.882 |
| S3 | dk | fig3_boundaries_middle | economo omnibus | 7.07e-09 (MS) | 0.696 | 0.882 | — | 0.882 |
| S3 | node | pc2_delta | mesulam omnibus | 0.899 (MS) | 0.708 | 0.883 | — | 0.883 |
| S1 | dk | fig3_boundaries_middle | mesulam omnibus | 4.53e-09 (MS) | 0.709 | 0.883 | — | 0.883 |
| S3 | node | r9_a_slope | mesulam omnibus | 0.00649 (MS) | 0.717 | 0.883 | — | 0.883 |
| S1 | dk | pc1_delta | mesulam omnibus | 0.017 (MS) | 0.720 | 0.883 | — | 0.883 |
| S3 | node | pc2_delta | layer IV partial ρ | 0.025 (ρ) | 0.732 | 0.890 | — | 0.890 |
| S2 | node | r9_b_slope | layer IV ρ | 0.017 (ρ) | 0.757 | 0.896 | — | 0.896 |
| S1 | dk | pc2_delta | economo omnibus | 0.028 (MS) | 0.761 | 0.896 | — | 0.896 |
| S1 | node | pc1_delta | layer IV partial ρ | -0.022 (ρ) | 0.761 | 0.896 | — | 0.896 |
| S1 | node | depth_contrast | economo omnibus | 0.131 (MS) | 0.762 | 0.896 | — | 0.896 |
| S3 | node | r9_a_slope | layer IV partial ρ | -0.019 (ρ) | 0.766 | 0.896 | — | 0.896 |
| S3 | dk | pc1_delta | economo omnibus | 0.099 (MS) | 0.782 | 0.908 | — | 0.908 |
| S1 | node | r9_a_slope | layer IV ρ | -0.00996 (ρ) | 0.839 | 0.960 | — | 0.960 |
| S1 | node | r9_b_slope | layer IV ρ | -0.013 (ρ) | 0.841 | 0.960 | — | 0.960 |
| S1 | node | r9_b_slope | economo omnibus | 0.00208 (MS) | 0.850 | 0.960 | — | 0.960 |
| S1 | node | pc1_delta | mesulam omnibus | 1.627 (MS) | 0.862 | 0.960 | — | 0.960 |
| S1 | node | r9_a_slope | mesulam omnibus | 0.00392 (MS) | 0.864 | 0.960 | — | 0.960 |
| S3 | dk | r9_a_slope | layer IV ρ | 0.044 (ρ) | 0.874 | 0.960 | — | 0.960 |
| S1 | dk | depth_contrast | economo omnibus | 0.00302 (MS) | 0.876 | 0.960 | — | 0.960 |
| S1 | node | fig3_boundaries_middle | layer IV partial ρ | -0.020 (ρ) | 0.884 | 0.960 | — | 0.960 |
| S1 | node | r9_b_slope | layer IV partial ρ | -0.00934 (ρ) | 0.885 | 0.960 | — | 0.960 |
| S1 | dk | fig3_boundaries_middle | economo omnibus | 6.08e-09 (MS) | 0.891 | 0.960 | — | 0.960 |
| S1 | node | r9_a_slope | economo omnibus | 0.00373 (MS) | 0.898 | 0.960 | — | 0.960 |
| S3 | dk | pc3_delta | layer IV partial ρ | 0.018 (ρ) | 0.903 | 0.960 | — | 0.960 |
| S2 | node | r9_b_slope | layer IV partial ρ | 0.00625 (ρ) | 0.911 | 0.962 | — | 0.962 |
| S2 | node | r9_b_slope | economo omnibus | 0.00191 (MS) | 0.923 | 0.962 | — | 0.962 |
| S3 | dk | pc3_delta | layer IV ρ | 0.016 (ρ) | 0.927 | 0.962 | — | 0.962 |
| S3 | dk | pc2_delta | mesulam omnibus | 0.016 (MS) | 0.935 | 0.962 | — | 0.962 |
| S3 | node | r9_b_slope | economo omnibus | 0.00186 (MS) | 0.937 | 0.962 | — | 0.962 |
| S1 | node | fig3_boundaries_middle | mesulam omnibus | 3.4e-07 (MS) | 0.949 | 0.968 | — | 0.968 |
| S1 | node | r9_a_slope | layer IV partial ρ | 0.00238 (ρ) | 0.960 | 0.973 | — | 0.973 |
| S3 | node | pc1_delta | economo omnibus | 4.595 (MS) | 0.968 | 0.974 | — | 0.974 |
| S1 | node | fig3_boundaries_middle | layer IV ρ | -0.00381 (ρ) | 0.981 | 0.981 | — | 0.981 |

S4 (DK leave-one-out) is descriptive and has no spin p; see `sensitivity_dk_loo.csv`.
