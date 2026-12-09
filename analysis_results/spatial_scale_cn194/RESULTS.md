# Unified spatial-scale age prediction

CN194; full 0–100% 21-depth profiles; original CN196 20-repeat nested 5×5 fold assignments retained after excluding D0271/D0285; all models refitted; log MD primary, raw MD sensitivity. Training-only mean imputation, unpenalized sex/protocol/coverage covariates, residual standardization; mandatory thickness sensitivity. 29-point alpha grid 10^-6 to 10^8, selected by pooled inner-validation MSE.

All differences are candidate − ico4; positive ΔR² differences favor the candidate. Paired subject bootstrap uses 10,000 common draws of mean subject losses across repeats, recalculating age variance each draw. No repeat or fold is treated as an independent participant. CIs condition on the fixed fitted OOF predictions.

## Primary log MD

| analysis | md_transform | scale | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | mae | mae_ci_low | mae_ci_high | r2 | r2_ci_low | r2_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | 0.507428 | 0.403052 | 0.608788 | 5.685641 | 5.062950 | 6.339016 | 0.511724 | 0.399391 | 0.598636 |
| primary | log | Schaefer100 | 0.513655 | 0.415889 | 0.611217 | 5.652274 | 5.043915 | 6.291294 | 0.517951 | 0.414808 | 0.600210 |
| primary | log | Schaefer200 | 0.541111 | 0.448121 | 0.635736 | 5.488734 | 4.892197 | 6.102461 | 0.545407 | 0.451176 | 0.622570 |
| primary | log | Schaefer400 | 0.549665 | 0.452275 | 0.648694 | 5.412380 | 4.823434 | 6.023689 | 0.553961 | 0.462763 | 0.632496 |
| primary | log | ico3 | 0.467513 | 0.385622 | 0.554654 | 5.942875 | 5.297077 | 6.609908 | 0.471809 | 0.382275 | 0.546615 |
| primary | log | ico4 | 0.522001 | 0.436529 | 0.612371 | 5.541286 | 4.904573 | 6.186301 | 0.526297 | 0.446678 | 0.597239 |
| primary | log | ico5 | 0.514334 | 0.427949 | 0.606596 | 5.601542 | 4.964073 | 6.252730 | 0.518630 | 0.436958 | 0.591278 |
| primary | log | fsaverage | 0.516518 | 0.432151 | 0.607115 | 5.609755 | 4.976247 | 6.258913 | 0.520814 | 0.440629 | 0.592263 |

| analysis | md_transform | scale | reference | test | delta_r2_difference | ci_low | ci_high | ci90_low | ci90_high | mae_difference | mae_ci_low | mae_ci_high | p_bootstrap | p_lower | p_upper | p_holm_32 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | ico4 | two_sided_difference | -0.014573 | -0.079365 | 0.034736 | -0.067838 | 0.027088 | 0.144355 | -0.128322 | 0.439099 | 0.611239 | nan | nan | 1.000000 | False |
| primary | log | Schaefer100 | ico4 | two_sided_difference | -0.008346 | -0.061013 | 0.035267 | -0.052242 | 0.029163 | 0.110988 | -0.161800 | 0.390028 | 0.734127 | nan | nan | 1.000000 | False |
| primary | log | Schaefer200 | ico4 | two_sided_difference | 0.019111 | -0.026720 | 0.058524 | -0.018993 | 0.051893 | -0.052552 | -0.315577 | 0.214728 | 0.367263 | nan | nan | 1.000000 | False |
| primary | log | Schaefer400 | ico4 | two_sided_difference | 0.027665 | -0.012322 | 0.064004 | -0.005680 | 0.058188 | -0.128906 | -0.392386 | 0.132329 | 0.153385 | nan | nan | 1.000000 | False |
| primary | log | ico3 | ico4 | two_sided_difference | -0.054488 | -0.083168 | -0.028678 | -0.078413 | -0.032871 | 0.401588 | 0.225229 | 0.579502 | 0.000300 | nan | nan | 0.009299 | True |
| primary | log | ico5 | ico4 | two_sided_difference | -0.007667 | -0.019585 | 0.004250 | -0.017671 | 0.002254 | 0.060255 | -0.021051 | 0.139594 | 0.198980 | nan | nan | 1.000000 | False |
| primary | log | ico5 | ico4 | equivalence_margin_0.01 | -0.007667 | -0.019585 | 0.004250 | -0.017671 | 0.002254 | 0.060255 | -0.021051 | 0.139594 | 0.353365 | 0.353365 | 0.001200 | 1.000000 | False |
| primary | log | fsaverage | ico4 | two_sided_difference | -0.005483 | -0.017448 | 0.006549 | -0.015645 | 0.004548 | 0.068469 | -0.018665 | 0.154164 | 0.368963 | nan | nan | 1.000000 | False |

## Raw MD sensitivity and thickness sensitivity

| analysis | md_transform | scale | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | mae | mae_ci_low | mae_ci_high | r2 | r2_ci_low | r2_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | 0.507428 | 0.403052 | 0.608788 | 5.685641 | 5.062950 | 6.339016 | 0.511724 | 0.399391 | 0.598636 |
| primary | log | Schaefer100 | 0.513655 | 0.415889 | 0.611217 | 5.652274 | 5.043915 | 6.291294 | 0.517951 | 0.414808 | 0.600210 |
| primary | log | Schaefer200 | 0.541111 | 0.448121 | 0.635736 | 5.488734 | 4.892197 | 6.102461 | 0.545407 | 0.451176 | 0.622570 |
| primary | log | Schaefer400 | 0.549665 | 0.452275 | 0.648694 | 5.412380 | 4.823434 | 6.023689 | 0.553961 | 0.462763 | 0.632496 |
| primary | log | ico3 | 0.467513 | 0.385622 | 0.554654 | 5.942875 | 5.297077 | 6.609908 | 0.471809 | 0.382275 | 0.546615 |
| primary | log | ico4 | 0.522001 | 0.436529 | 0.612371 | 5.541286 | 4.904573 | 6.186301 | 0.526297 | 0.446678 | 0.597239 |
| primary | log | ico5 | 0.514334 | 0.427949 | 0.606596 | 5.601542 | 4.964073 | 6.252730 | 0.518630 | 0.436958 | 0.591278 |
| primary | log | fsaverage | 0.516518 | 0.432151 | 0.607115 | 5.609755 | 4.976247 | 6.258913 | 0.520814 | 0.440629 | 0.592263 |
| primary | raw | DK | 0.526059 | 0.431183 | 0.623102 | 5.565587 | 4.947848 | 6.199047 | 0.530355 | 0.429780 | 0.611564 |
| primary | raw | Schaefer100 | 0.527045 | 0.435622 | 0.623370 | 5.558927 | 4.941406 | 6.198118 | 0.531341 | 0.435108 | 0.610661 |
| primary | raw | Schaefer200 | 0.549789 | 0.457755 | 0.645446 | 5.407924 | 4.806536 | 6.010414 | 0.554085 | 0.463307 | 0.629860 |
| primary | raw | Schaefer400 | 0.556953 | 0.461395 | 0.656868 | 5.334827 | 4.734395 | 5.950022 | 0.561249 | 0.472441 | 0.638332 |
| primary | raw | ico3 | 0.482278 | 0.398348 | 0.573894 | 5.824083 | 5.176534 | 6.482280 | 0.486574 | 0.396732 | 0.562103 |
| primary | raw | ico4 | 0.537847 | 0.451573 | 0.630394 | 5.403361 | 4.772327 | 6.047925 | 0.542143 | 0.462063 | 0.614301 |
| primary | raw | ico5 | 0.531022 | 0.443896 | 0.625288 | 5.450725 | 4.814607 | 6.097260 | 0.535318 | 0.452779 | 0.609054 |
| primary | raw | fsaverage | 0.533592 | 0.448534 | 0.626169 | 5.457131 | 4.827069 | 6.097834 | 0.537888 | 0.455531 | 0.610435 |
| thickness_adjusted | log | DK | 0.264912 | 0.170583 | 0.363225 | 5.480989 | 4.874906 | 6.128053 | 0.537039 | 0.427953 | 0.621274 |
| thickness_adjusted | log | Schaefer100 | 0.269598 | 0.177572 | 0.369665 | 5.446123 | 4.833730 | 6.090636 | 0.541725 | 0.439168 | 0.623466 |
| thickness_adjusted | log | Schaefer200 | 0.288968 | 0.195350 | 0.391319 | 5.327750 | 4.730156 | 5.946855 | 0.561095 | 0.463155 | 0.638533 |
| thickness_adjusted | log | Schaefer400 | 0.296283 | 0.201675 | 0.399807 | 5.322978 | 4.740940 | 5.933832 | 0.568410 | 0.476219 | 0.645162 |
| thickness_adjusted | log | ico3 | 0.226730 | 0.154444 | 0.308094 | 5.792195 | 5.170548 | 6.453190 | 0.498857 | 0.398475 | 0.579742 |
| thickness_adjusted | log | ico4 | 0.270226 | 0.193129 | 0.357560 | 5.434127 | 4.815190 | 6.084954 | 0.542354 | 0.449245 | 0.619572 |
| thickness_adjusted | log | ico5 | 0.263848 | 0.187324 | 0.350508 | 5.482987 | 4.861709 | 6.139681 | 0.535975 | 0.441633 | 0.614128 |
| thickness_adjusted | log | fsaverage | 0.268544 | 0.193017 | 0.354572 | 5.472638 | 4.858163 | 6.117473 | 0.540671 | 0.446920 | 0.617533 |
| thickness_adjusted | raw | DK | 0.278566 | 0.186755 | 0.378212 | 5.380656 | 4.775997 | 6.018608 | 0.550693 | 0.449899 | 0.631111 |
| thickness_adjusted | raw | Schaefer100 | 0.273676 | 0.183366 | 0.373140 | 5.423137 | 4.812250 | 6.061060 | 0.545803 | 0.446756 | 0.625425 |
| thickness_adjusted | raw | Schaefer200 | 0.296603 | 0.201378 | 0.401731 | 5.264437 | 4.670223 | 5.875149 | 0.568730 | 0.473722 | 0.645073 |
| thickness_adjusted | raw | Schaefer400 | 0.300491 | 0.204376 | 0.407182 | 5.268941 | 4.681561 | 5.879208 | 0.572618 | 0.480610 | 0.649025 |
| thickness_adjusted | raw | ico3 | 0.236075 | 0.162143 | 0.320240 | 5.695556 | 5.067906 | 6.356818 | 0.508202 | 0.407681 | 0.589325 |
| thickness_adjusted | raw | ico4 | 0.279668 | 0.201041 | 0.370186 | 5.336081 | 4.721059 | 5.984767 | 0.551796 | 0.458600 | 0.628574 |
| thickness_adjusted | raw | ico5 | 0.272043 | 0.193191 | 0.362232 | 5.387452 | 4.766583 | 6.043572 | 0.544170 | 0.449890 | 0.622955 |
| thickness_adjusted | raw | fsaverage | 0.276557 | 0.198956 | 0.365815 | 5.376880 | 4.763490 | 6.023359 | 0.548684 | 0.454979 | 0.625937 |

| analysis | md_transform | scale | reference | test | delta_r2_difference | ci_low | ci_high | ci90_low | ci90_high | mae_difference | mae_ci_low | mae_ci_high | p_bootstrap | p_lower | p_upper | p_holm_32 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | ico4 | two_sided_difference | -0.014573 | -0.079365 | 0.034736 | -0.067838 | 0.027088 | 0.144355 | -0.128322 | 0.439099 | 0.611239 | nan | nan | 1.000000 | False |
| primary | log | Schaefer100 | ico4 | two_sided_difference | -0.008346 | -0.061013 | 0.035267 | -0.052242 | 0.029163 | 0.110988 | -0.161800 | 0.390028 | 0.734127 | nan | nan | 1.000000 | False |
| primary | log | Schaefer200 | ico4 | two_sided_difference | 0.019111 | -0.026720 | 0.058524 | -0.018993 | 0.051893 | -0.052552 | -0.315577 | 0.214728 | 0.367263 | nan | nan | 1.000000 | False |
| primary | log | Schaefer400 | ico4 | two_sided_difference | 0.027665 | -0.012322 | 0.064004 | -0.005680 | 0.058188 | -0.128906 | -0.392386 | 0.132329 | 0.153385 | nan | nan | 1.000000 | False |
| primary | log | ico3 | ico4 | two_sided_difference | -0.054488 | -0.083168 | -0.028678 | -0.078413 | -0.032871 | 0.401588 | 0.225229 | 0.579502 | 0.000300 | nan | nan | 0.009299 | True |
| primary | log | ico5 | ico4 | two_sided_difference | -0.007667 | -0.019585 | 0.004250 | -0.017671 | 0.002254 | 0.060255 | -0.021051 | 0.139594 | 0.198980 | nan | nan | 1.000000 | False |
| primary | log | ico5 | ico4 | equivalence_margin_0.01 | -0.007667 | -0.019585 | 0.004250 | -0.017671 | 0.002254 | 0.060255 | -0.021051 | 0.139594 | 0.353365 | 0.353365 | 0.001200 | 1.000000 | False |
| primary | log | fsaverage | ico4 | two_sided_difference | -0.005483 | -0.017448 | 0.006549 | -0.015645 | 0.004548 | 0.068469 | -0.018665 | 0.154164 | 0.368963 | nan | nan | 1.000000 | False |
| primary | raw | DK | ico4 | two_sided_difference | -0.011788 | -0.059675 | 0.027233 | -0.051218 | 0.021277 | 0.162226 | -0.074021 | 0.415662 | 0.590041 | nan | nan | 1.000000 | False |
| primary | raw | Schaefer100 | ico4 | two_sided_difference | -0.010802 | -0.051231 | 0.023808 | -0.044432 | 0.018563 | 0.155566 | -0.078112 | 0.392741 | 0.571243 | nan | nan | 1.000000 | False |
| primary | raw | Schaefer200 | ico4 | two_sided_difference | 0.011943 | -0.027405 | 0.046213 | -0.020766 | 0.040618 | 0.004563 | -0.234308 | 0.248533 | 0.523148 | nan | nan | 1.000000 | False |
| primary | raw | Schaefer400 | ico4 | two_sided_difference | 0.019106 | -0.014479 | 0.050835 | -0.009083 | 0.045532 | -0.068534 | -0.293596 | 0.156242 | 0.253775 | nan | nan | 1.000000 | False |
| primary | raw | ico3 | ico4 | two_sided_difference | -0.055569 | -0.081374 | -0.032471 | -0.077130 | -0.036161 | 0.420722 | 0.257476 | 0.585471 | 0.000100 | nan | nan | 0.003200 | True |
| primary | raw | ico5 | ico4 | two_sided_difference | -0.006825 | -0.018185 | 0.004266 | -0.016384 | 0.002505 | 0.047364 | -0.032485 | 0.126204 | 0.228077 | nan | nan | 1.000000 | False |
| primary | raw | ico5 | ico4 | equivalence_margin_0.01 | -0.006825 | -0.018185 | 0.004266 | -0.016384 | 0.002505 | 0.047364 | -0.032485 | 0.126204 | 0.288571 | 0.288571 | 0.001600 | 1.000000 | False |
| primary | raw | fsaverage | ico4 | two_sided_difference | -0.004255 | -0.016138 | 0.007340 | -0.014186 | 0.005507 | 0.053770 | -0.034073 | 0.137653 | 0.476552 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | DK | ico4 | two_sided_difference | -0.005314 | -0.063204 | 0.041377 | -0.052415 | 0.034609 | 0.046862 | -0.210172 | 0.316689 | 0.841216 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | Schaefer100 | ico4 | two_sided_difference | -0.000628 | -0.048756 | 0.042037 | -0.041126 | 0.034675 | 0.011996 | -0.249482 | 0.282660 | 0.976902 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | Schaefer200 | ico4 | two_sided_difference | 0.018742 | -0.027111 | 0.060095 | -0.019572 | 0.053394 | -0.106377 | -0.372786 | 0.166223 | 0.387961 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | Schaefer400 | ico4 | two_sided_difference | 0.026056 | -0.013034 | 0.063448 | -0.006639 | 0.057718 | -0.111149 | -0.357117 | 0.132881 | 0.175782 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | ico3 | ico4 | two_sided_difference | -0.043496 | -0.069662 | -0.020052 | -0.065400 | -0.023697 | 0.358068 | 0.199469 | 0.520697 | 0.001000 | nan | nan | 0.028997 | True |
| thickness_adjusted | log | ico5 | ico4 | two_sided_difference | -0.006379 | -0.017955 | 0.004925 | -0.016034 | 0.003114 | 0.048860 | -0.031700 | 0.129307 | 0.274673 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | ico5 | ico4 | equivalence_margin_0.01 | -0.006379 | -0.017955 | 0.004925 | -0.016034 | 0.003114 | 0.048860 | -0.031700 | 0.129307 | 0.269573 | 0.269573 | 0.002300 | 1.000000 | False |
| thickness_adjusted | log | fsaverage | ico4 | two_sided_difference | -0.001682 | -0.014421 | 0.011054 | -0.012415 | 0.008915 | 0.038511 | -0.047814 | 0.122495 | 0.797320 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | DK | ico4 | two_sided_difference | -0.001103 | -0.046256 | 0.037967 | -0.038774 | 0.032160 | 0.044575 | -0.183696 | 0.286858 | 0.954905 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | Schaefer100 | ico4 | two_sided_difference | -0.005992 | -0.046412 | 0.030347 | -0.039661 | 0.024819 | 0.087055 | -0.142237 | 0.324710 | 0.758924 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | Schaefer200 | ico4 | two_sided_difference | 0.016934 | -0.025234 | 0.054822 | -0.018363 | 0.048683 | -0.071644 | -0.321107 | 0.186616 | 0.393461 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | Schaefer400 | ico4 | two_sided_difference | 0.020822 | -0.015925 | 0.055685 | -0.009240 | 0.049948 | -0.067141 | -0.295829 | 0.164085 | 0.246675 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | ico3 | ico4 | two_sided_difference | -0.043594 | -0.068393 | -0.021697 | -0.064317 | -0.024787 | 0.359474 | 0.202776 | 0.516945 | 0.000500 | nan | nan | 0.014999 | True |
| thickness_adjusted | raw | ico5 | ico4 | two_sided_difference | -0.007626 | -0.018829 | 0.003138 | -0.016987 | 0.001441 | 0.051371 | -0.028053 | 0.127589 | 0.172483 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | ico5 | ico4 | equivalence_margin_0.01 | -0.007626 | -0.018829 | 0.003138 | -0.016987 | 0.001441 | 0.051371 | -0.028053 | 0.127589 | 0.337166 | 0.337166 | 0.000700 | 1.000000 | False |
| thickness_adjusted | raw | fsaverage | ico4 | two_sided_difference | -0.003111 | -0.015679 | 0.009168 | -0.013528 | 0.007162 | 0.040798 | -0.044040 | 0.122243 | 0.620538 | nan | nan | 1.000000 | False |

## Interpretation and multiplicity

95% and 90% intervals are pointwise percentile intervals. A fixed 32-test Holm family includes 7 two-sided comparisons and 1 ico5-vs-ico4 TOST equivalence test for each transform × covariate analysis. TOST margins were user-confirmed before viewing these results: (−0.01,+0.01) ΔR². Equivalence requires 90% CI strictly inside the margins and Holm-adjusted max(one-sided p values)<0.05; nonsignificance of a difference is insufficient. CI inclusion of zero does not imply equality. Two-sided difference p values use centered bootstrap-error tails; equivalence p values use percentile boundary tails (not a null-centered test); both use plus-one correction.

DK/Schaefer parcel pooling and ico/full column sampling differ in both spatial aggregation and sampling density. “Plateau after ico4” is only supported to the prespecified tolerance for the tested ico4-to-ico5 step if equivalence passes; it does not establish equivalence to every finer scale.

## ico4 diagnostics (descriptive)

| variant | repeats | mae | r2 | delta_r2 |
| --- | --- | --- | --- | --- |
| inner_mae | 20 | 5.540807 | 0.526393 | 0.522097 |
| intercept_only | 20 | 5.534725 | 0.533229 | 0.543264 |
| log_middle | 20 | 5.631178 | 0.507915 | 0.503619 |
| log_pial | 20 | 5.503165 | 0.531713 | 0.527417 |
| log_white | 20 | 6.765760 | 0.336383 | 0.332087 |
| median_imputation | 20 | 5.541529 | 0.526107 | 0.521811 |
| old_alpha | 20 | 5.541286 | 0.526297 | 0.522001 |
| old_split | 1 | 5.453289 | 0.547885 | 0.507337 |
| raw_middle | 20 | 5.518974 | 0.524618 | 0.520322 |
| raw_pial | 20 | 5.407272 | 0.544715 | 0.540419 |
| raw_white | 20 | 6.649098 | 0.352928 | 0.348632 |
| unified_log | 20 | 5.541286 | 0.526297 | 0.522001 |
| unified_log_repeat0 | 1 | 5.625517 | 0.499929 | 0.523819 |
| unified_raw | 20 | 5.403361 | 0.542143 | 0.537847 |
| unified_raw_repeat0 | 1 | 5.512586 | 0.516422 | 0.540312 |

| variant | reference | metric | estimate | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| unified_raw | unified_log | r2_difference | 0.015846 | 0.004694 | 0.027449 |
| unified_raw | unified_log | mae_difference_years | -0.137925 | -0.224877 | -0.054311 |
| unified_log_repeat0 | unified_log | r2_difference | -0.026368 | -0.060744 | 0.001981 |
| unified_log_repeat0 | unified_log | mae_difference_years | 0.084231 | -0.048745 | 0.223916 |
| unified_raw_repeat0 | unified_raw | r2_difference | -0.025721 | -0.059299 | 0.001574 |
| unified_raw_repeat0 | unified_raw | mae_difference_years | 0.109225 | -0.023866 | 0.251139 |
| intercept_only | unified_log | r2_difference | 0.006932 | -0.025871 | 0.039590 |
| intercept_only | unified_log | mae_difference_years | -0.006561 | -0.233316 | 0.213353 |
| old_alpha | unified_log | r2_difference | -0.000000 | -0.000000 | 0.000000 |
| old_alpha | unified_log | mae_difference_years | 0.000000 | -0.000000 | 0.000000 |
| old_split | unified_log_repeat0 | r2_difference | 0.047956 | 0.005151 | 0.105504 |
| old_split | unified_log_repeat0 | mae_difference_years | -0.172228 | -0.383345 | 0.020252 |
| median_imputation | unified_log | r2_difference | -0.000190 | -0.000688 | 0.000300 |
| median_imputation | unified_log | mae_difference_years | 0.000243 | -0.003031 | 0.003509 |
| inner_mae | unified_log | r2_difference | 0.000096 | -0.000015 | 0.000220 |
| inner_mae | unified_log | mae_difference_years | -0.000479 | -0.001319 | 0.000335 |
| raw_pial | log_pial | r2_difference | 0.013001 | 0.001109 | 0.024990 |
| raw_pial | log_pial | mae_difference_years | -0.095893 | -0.188422 | -0.005444 |
| raw_middle | log_middle | r2_difference | 0.016703 | 0.003803 | 0.029932 |
| raw_middle | log_middle | mae_difference_years | -0.112203 | -0.215842 | -0.007455 |
| raw_white | log_white | r2_difference | 0.016545 | 0.001514 | 0.032432 |
| raw_white | log_white | mae_difference_years | -0.116662 | -0.216602 | -0.021300 |

Single-repeat diagnostics report split variability for repeat 0, not a causal benefit of repeating CV. Old-split comparison changes only the split relative to unified repeat 0. Intercept-only changes the covariate baseline too, so compare absolute R² and MAE, not ΔR² across those variants. Each other setting changes alone; effects need not add because settings can interact. Additional one-factor diagnostics isolate median imputation and mean-fold inner MAE selection used by old Fig5. Pial=0–15%, middle=20–80%, white=85–100%; raw-log differences are compared within each identical band. These results can locate an association with boundary depths but cannot establish CSF contamination as its cause.

## Supersession

This unified analysis supersedes the legacy Figure5 age-prediction numbers for manuscript reporting. Historical raw-MD single-split results remain archived for provenance only. This is a new analysis fixed after earlier results were seen, not an original blind preregistration. All outer and inner split IDs were verified against the CN196 splits after the two exclusions. Predictions were refitted, not copied or subset from CN196.
