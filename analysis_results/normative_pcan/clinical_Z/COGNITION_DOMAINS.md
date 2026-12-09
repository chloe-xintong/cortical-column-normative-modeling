# R7-B cognition split by GCC domain (2026-12-03)

This is the preregistered exploratory B8 domain analysis, requested by the user after the partial main results. The five domain scores come from the same QIAL-matched visit as scan-time diagnosis and Global Cognition Composite. All 217 C participants matched by `PTID_clean` and `VISITNUM`; matched GCC values are identical to the Figure 7 cohort input. The source path and SHA-256 are in `cognition_domain_metadata.json`. Domain sources are Memory (UDSBENTD), Executive Function (TRAILB), Processing Speed (TRAILA), Language (ANIMALS, UDSVERFC, UDSVERLC, UDSVERTN), and Visuospatial (UDSBENTC).

Each domain was separately regressed on Z2/PCA-N burden standardized within its complete-case sample, age, sex, and valid coverage using OLS with HC3 standard errors. The table shows effect per one SD higher burden, expressed in that domain's SD units. The second column adds diagnosis as a sensitivity check. No p values are reported; these five related outcomes are exploratory and have not been multiplicity corrected.

| Domain | Complete cases | Age/sex/coverage β [95% CI] | Also adjust diagnosis β [95% CI] |
|---|---:|---:|---:|
| Memory | 216 | −0.071 [−0.310, 0.168] | 0.020 [−0.133, 0.172] |
| Executive function | 214 | −0.339 [−0.623, −0.055] | −0.210 [−0.435, 0.014] |
| Processing speed | 217 | −0.335 [−0.637, −0.034] | −0.203 [−0.392, −0.015] |
| Language | 217 | −0.075 [−0.240, 0.090] | −0.025 [−0.178, 0.128] |
| Visuospatial | 216 | −0.293 [−0.715, 0.129] | −0.170 [−0.409, 0.068] |

The pattern is strongest for executive function and processing speed in the R7-B covariate model. After adding diagnosis, the executive-function interval includes zero while the processing-speed interval remains below zero. This is descriptive: the comparison across domains is not a formal test of differences among domain effects. The original primary Global Cognition Composite model remains unchanged (β −0.302 [−0.630, 0.026] GCC units per burden SD). Full numeric estimates are in `cognition_domain_results.csv`.

The larger R7-B analysis remains incomplete: control models, paired bootstrap comparisons, several sensitivities and maps are outstanding. This domain report does not constitute STOP C.
