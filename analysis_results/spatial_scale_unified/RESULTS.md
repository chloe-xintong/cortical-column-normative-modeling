# Unified spatial-scale age prediction

CN196; full 0–100% 21-depth profiles; shared 20-repeat nested 5×5 folds; log MD primary, raw MD sensitivity. Training-only mean imputation, unpenalized sex/protocol/coverage covariates, residual standardization; mandatory thickness sensitivity. 29-point alpha grid 10^-6 to 10^8, selected by pooled inner-validation MSE.

All differences are candidate − ico4; positive ΔR² differences favor the candidate. Paired subject bootstrap uses 10,000 common draws of mean subject losses across repeats, recalculating age variance each draw. No repeat or fold is treated as an independent participant. CIs condition on the fixed fitted OOF predictions.

## Primary log MD

| analysis | md_transform | scale | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | mae | mae_ci_low | mae_ci_high | r2 | r2_ci_low | r2_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | 0.479868 | 0.377931 | 0.582083 | 5.799839 | 5.171034 | 6.456044 | 0.487090 | 0.379149 | 0.574499 |
| primary | log | Schaefer100 | 0.506134 | 0.412010 | 0.602704 | 5.680745 | 5.090362 | 6.316221 | 0.513355 | 0.414599 | 0.594208 |
| primary | log | Schaefer200 | 0.517787 | 0.424067 | 0.613817 | 5.600384 | 5.024422 | 6.223565 | 0.525008 | 0.429845 | 0.604066 |
| primary | log | Schaefer400 | 0.528568 | 0.425495 | 0.630273 | 5.487258 | 4.900304 | 6.112161 | 0.535790 | 0.439414 | 0.617999 |
| primary | log | ico3 | 0.466132 | 0.382261 | 0.553653 | 5.921022 | 5.297067 | 6.579069 | 0.473354 | 0.386727 | 0.548596 |
| primary | log | ico4 | 0.519428 | 0.431510 | 0.610663 | 5.540729 | 4.925964 | 6.174578 | 0.526650 | 0.448483 | 0.597329 |
| primary | log | ico5 | 0.511096 | 0.421996 | 0.603672 | 5.601217 | 4.985551 | 6.243634 | 0.518317 | 0.438396 | 0.591072 |
| primary | log | fsaverage | 0.514258 | 0.427809 | 0.605190 | 5.603112 | 4.993146 | 6.236695 | 0.521480 | 0.442374 | 0.592976 |

| analysis | md_transform | scale | reference | test | delta_r2_difference | ci_low | ci_high | ci90_low | ci90_high | mae_difference | mae_ci_low | mae_ci_high | p_bootstrap | p_lower | p_upper | p_holm_32 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | ico4 | two_sided_difference | -0.039560 | -0.102297 | 0.009179 | -0.091312 | 0.002547 | 0.259110 | -0.009804 | 0.544416 | 0.158584 | nan | nan | 1.000000 | False |
| primary | log | Schaefer100 | ico4 | two_sided_difference | -0.013295 | -0.065140 | 0.030253 | -0.056440 | 0.023700 | 0.140016 | -0.133112 | 0.420642 | 0.582342 | nan | nan | 1.000000 | False |
| primary | log | Schaefer200 | ico4 | two_sided_difference | -0.001641 | -0.053871 | 0.041088 | -0.044922 | 0.034701 | 0.059656 | -0.217432 | 0.345574 | 0.940706 | nan | nan | 1.000000 | False |
| primary | log | Schaefer400 | ico4 | two_sided_difference | 0.009140 | -0.042948 | 0.050743 | -0.033639 | 0.044658 | -0.053471 | -0.320626 | 0.229009 | 0.684332 | nan | nan | 1.000000 | False |
| primary | log | ico3 | ico4 | two_sided_difference | -0.053296 | -0.082353 | -0.028110 | -0.077438 | -0.032387 | 0.380293 | 0.203354 | 0.562518 | 0.000300 | nan | nan | 0.009299 | True |
| primary | log | ico5 | ico4 | two_sided_difference | -0.008332 | -0.020193 | 0.003336 | -0.018241 | 0.001547 | 0.060488 | -0.019521 | 0.142618 | 0.168683 | nan | nan | 1.000000 | False |
| primary | log | ico5 | ico4 | equivalence_margin_0.01 | -0.008332 | -0.020193 | 0.003336 | -0.018241 | 0.001547 | 0.060488 | -0.019521 | 0.142618 | 0.392461 | 0.392461 | 0.001100 | 1.000000 | False |
| primary | log | fsaverage | ico4 | two_sided_difference | -0.005170 | -0.017424 | 0.007019 | -0.015397 | 0.004912 | 0.062384 | -0.023089 | 0.149314 | 0.393461 | nan | nan | 1.000000 | False |

## Raw MD sensitivity and thickness sensitivity

| analysis | md_transform | scale | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | mae | mae_ci_low | mae_ci_high | r2 | r2_ci_low | r2_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | 0.479868 | 0.377931 | 0.582083 | 5.799839 | 5.171034 | 6.456044 | 0.487090 | 0.379149 | 0.574499 |
| primary | log | Schaefer100 | 0.506134 | 0.412010 | 0.602704 | 5.680745 | 5.090362 | 6.316221 | 0.513355 | 0.414599 | 0.594208 |
| primary | log | Schaefer200 | 0.517787 | 0.424067 | 0.613817 | 5.600384 | 5.024422 | 6.223565 | 0.525008 | 0.429845 | 0.604066 |
| primary | log | Schaefer400 | 0.528568 | 0.425495 | 0.630273 | 5.487258 | 4.900304 | 6.112161 | 0.535790 | 0.439414 | 0.617999 |
| primary | log | ico3 | 0.466132 | 0.382261 | 0.553653 | 5.921022 | 5.297067 | 6.579069 | 0.473354 | 0.386727 | 0.548596 |
| primary | log | ico4 | 0.519428 | 0.431510 | 0.610663 | 5.540729 | 4.925964 | 6.174578 | 0.526650 | 0.448483 | 0.597329 |
| primary | log | ico5 | 0.511096 | 0.421996 | 0.603672 | 5.601217 | 4.985551 | 6.243634 | 0.518317 | 0.438396 | 0.591072 |
| primary | log | fsaverage | 0.514258 | 0.427809 | 0.605190 | 5.603112 | 4.993146 | 6.236695 | 0.521480 | 0.442374 | 0.592976 |
| primary | raw | DK | 0.504824 | 0.413396 | 0.601829 | 5.673770 | 5.062514 | 6.314635 | 0.512045 | 0.417780 | 0.591669 |
| primary | raw | Schaefer100 | 0.515181 | 0.423939 | 0.611045 | 5.615476 | 5.020829 | 6.249664 | 0.522402 | 0.430319 | 0.599878 |
| primary | raw | Schaefer200 | 0.538240 | 0.445701 | 0.632678 | 5.473154 | 4.902968 | 6.089080 | 0.545461 | 0.456404 | 0.620029 |
| primary | raw | Schaefer400 | 0.546252 | 0.447136 | 0.645544 | 5.387780 | 4.806017 | 5.999073 | 0.553474 | 0.465438 | 0.630562 |
| primary | raw | ico3 | 0.480612 | 0.394801 | 0.570132 | 5.799557 | 5.174329 | 6.453883 | 0.487833 | 0.401072 | 0.564062 |
| primary | raw | ico4 | 0.536662 | 0.447206 | 0.629949 | 5.380364 | 4.766492 | 6.010250 | 0.543883 | 0.464700 | 0.615380 |
| primary | raw | ico5 | 0.529403 | 0.438431 | 0.623219 | 5.427128 | 4.808497 | 6.065149 | 0.536624 | 0.454753 | 0.609632 |
| primary | raw | fsaverage | 0.532637 | 0.444401 | 0.624637 | 5.428891 | 4.812194 | 6.057161 | 0.539858 | 0.459273 | 0.611741 |
| thickness_adjusted | log | DK | 0.252889 | 0.160503 | 0.347881 | 5.557160 | 4.969853 | 6.182698 | 0.528299 | 0.426838 | 0.611532 |
| thickness_adjusted | log | Schaefer100 | 0.268187 | 0.175278 | 0.364929 | 5.439270 | 4.851805 | 6.062911 | 0.543597 | 0.447284 | 0.625089 |
| thickness_adjusted | log | Schaefer200 | 0.282956 | 0.189192 | 0.382042 | 5.339170 | 4.768255 | 5.944490 | 0.558365 | 0.464696 | 0.636882 |
| thickness_adjusted | log | Schaefer400 | 0.288685 | 0.194451 | 0.389632 | 5.342640 | 4.778342 | 5.932956 | 0.564094 | 0.474079 | 0.640539 |
| thickness_adjusted | log | ico3 | 0.226211 | 0.153633 | 0.307430 | 5.760176 | 5.147636 | 6.388809 | 0.501621 | 0.405586 | 0.584032 |
| thickness_adjusted | log | ico4 | 0.271037 | 0.192726 | 0.357588 | 5.385751 | 4.787423 | 6.006050 | 0.546446 | 0.456047 | 0.624851 |
| thickness_adjusted | log | ico5 | 0.264634 | 0.186765 | 0.351793 | 5.434045 | 4.828896 | 6.064261 | 0.540044 | 0.448230 | 0.619159 |
| thickness_adjusted | log | fsaverage | 0.269325 | 0.192731 | 0.355081 | 5.423717 | 4.827078 | 6.050340 | 0.544734 | 0.453802 | 0.622662 |
| thickness_adjusted | raw | DK | 0.263708 | 0.173544 | 0.359331 | 5.480382 | 4.884792 | 6.104735 | 0.539117 | 0.443361 | 0.619251 |
| thickness_adjusted | raw | Schaefer100 | 0.269377 | 0.177072 | 0.366941 | 5.428754 | 4.835290 | 6.057293 | 0.544786 | 0.448192 | 0.624736 |
| thickness_adjusted | raw | Schaefer200 | 0.293399 | 0.197424 | 0.395402 | 5.263033 | 4.693582 | 5.868960 | 0.568809 | 0.477904 | 0.644879 |
| thickness_adjusted | raw | Schaefer400 | 0.297132 | 0.200953 | 0.401019 | 5.277597 | 4.716382 | 5.866971 | 0.572542 | 0.484686 | 0.647968 |
| thickness_adjusted | raw | ico3 | 0.235951 | 0.160814 | 0.318701 | 5.656615 | 5.044302 | 6.285521 | 0.511361 | 0.415804 | 0.594212 |
| thickness_adjusted | raw | ico4 | 0.280271 | 0.199736 | 0.369165 | 5.288612 | 4.691966 | 5.910153 | 0.555681 | 0.465807 | 0.633447 |
| thickness_adjusted | raw | ico5 | 0.272679 | 0.192883 | 0.361413 | 5.339881 | 4.736338 | 5.973606 | 0.548089 | 0.456779 | 0.627328 |
| thickness_adjusted | raw | fsaverage | 0.277178 | 0.198746 | 0.364790 | 5.330309 | 4.733186 | 5.958133 | 0.552588 | 0.461884 | 0.630791 |

| analysis | md_transform | scale | reference | test | delta_r2_difference | ci_low | ci_high | ci90_low | ci90_high | mae_difference | mae_ci_low | mae_ci_high | p_bootstrap | p_lower | p_upper | p_holm_32 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | ico4 | two_sided_difference | -0.039560 | -0.102297 | 0.009179 | -0.091312 | 0.002547 | 0.259110 | -0.009804 | 0.544416 | 0.158584 | nan | nan | 1.000000 | False |
| primary | log | Schaefer100 | ico4 | two_sided_difference | -0.013295 | -0.065140 | 0.030253 | -0.056440 | 0.023700 | 0.140016 | -0.133112 | 0.420642 | 0.582342 | nan | nan | 1.000000 | False |
| primary | log | Schaefer200 | ico4 | two_sided_difference | -0.001641 | -0.053871 | 0.041088 | -0.044922 | 0.034701 | 0.059656 | -0.217432 | 0.345574 | 0.940706 | nan | nan | 1.000000 | False |
| primary | log | Schaefer400 | ico4 | two_sided_difference | 0.009140 | -0.042948 | 0.050743 | -0.033639 | 0.044658 | -0.053471 | -0.320626 | 0.229009 | 0.684332 | nan | nan | 1.000000 | False |
| primary | log | ico3 | ico4 | two_sided_difference | -0.053296 | -0.082353 | -0.028110 | -0.077438 | -0.032387 | 0.380293 | 0.203354 | 0.562518 | 0.000300 | nan | nan | 0.009299 | True |
| primary | log | ico5 | ico4 | two_sided_difference | -0.008332 | -0.020193 | 0.003336 | -0.018241 | 0.001547 | 0.060488 | -0.019521 | 0.142618 | 0.168683 | nan | nan | 1.000000 | False |
| primary | log | ico5 | ico4 | equivalence_margin_0.01 | -0.008332 | -0.020193 | 0.003336 | -0.018241 | 0.001547 | 0.060488 | -0.019521 | 0.142618 | 0.392461 | 0.392461 | 0.001100 | 1.000000 | False |
| primary | log | fsaverage | ico4 | two_sided_difference | -0.005170 | -0.017424 | 0.007019 | -0.015397 | 0.004912 | 0.062384 | -0.023089 | 0.149314 | 0.393461 | nan | nan | 1.000000 | False |
| primary | raw | DK | ico4 | two_sided_difference | -0.031838 | -0.077070 | 0.005559 | -0.068862 | -0.000352 | 0.293407 | 0.051711 | 0.549113 | 0.123788 | nan | nan | 1.000000 | False |
| primary | raw | Schaefer100 | ico4 | two_sided_difference | -0.021482 | -0.062715 | 0.014076 | -0.056080 | 0.007974 | 0.235112 | -0.008077 | 0.485577 | 0.266973 | nan | nan | 1.000000 | False |
| primary | raw | Schaefer200 | ico4 | two_sided_difference | 0.001577 | -0.040917 | 0.038619 | -0.033503 | 0.032398 | 0.092791 | -0.167380 | 0.362139 | 0.937306 | nan | nan | 1.000000 | False |
| primary | raw | Schaefer400 | ico4 | two_sided_difference | 0.009590 | -0.027466 | 0.043112 | -0.020952 | 0.037847 | 0.007416 | -0.225230 | 0.242412 | 0.585941 | nan | nan | 1.000000 | False |
| primary | raw | ico3 | ico4 | two_sided_difference | -0.056050 | -0.081050 | -0.034049 | -0.076994 | -0.037414 | 0.419193 | 0.260404 | 0.581041 | 0.000100 | nan | nan | 0.003200 | True |
| primary | raw | ico5 | ico4 | two_sided_difference | -0.007259 | -0.018662 | 0.003798 | -0.016702 | 0.001945 | 0.046764 | -0.032427 | 0.129288 | 0.200280 | nan | nan | 1.000000 | False |
| primary | raw | ico5 | ico4 | equivalence_margin_0.01 | -0.007259 | -0.018662 | 0.003798 | -0.016702 | 0.001945 | 0.046764 | -0.032427 | 0.129288 | 0.312269 | 0.312269 | 0.001300 | 1.000000 | False |
| primary | raw | fsaverage | ico4 | two_sided_difference | -0.004025 | -0.016208 | 0.007837 | -0.014177 | 0.005729 | 0.048527 | -0.036993 | 0.137117 | 0.493751 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | DK | ico4 | two_sided_difference | -0.018148 | -0.069553 | 0.024100 | -0.060183 | 0.018166 | 0.171409 | -0.085608 | 0.451741 | 0.437556 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | Schaefer100 | ico4 | two_sided_difference | -0.002849 | -0.050034 | 0.038619 | -0.042340 | 0.032184 | 0.053519 | -0.210999 | 0.328839 | 0.899110 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | Schaefer200 | ico4 | two_sided_difference | 0.011919 | -0.032139 | 0.052159 | -0.024560 | 0.045335 | -0.046580 | -0.311859 | 0.221842 | 0.565743 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | Schaefer400 | ico4 | two_sided_difference | 0.017648 | -0.022870 | 0.054693 | -0.016247 | 0.048772 | -0.043110 | -0.295118 | 0.213573 | 0.364764 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | ico3 | ico4 | two_sided_difference | -0.044825 | -0.071422 | -0.021948 | -0.066546 | -0.025755 | 0.374426 | 0.211177 | 0.536770 | 0.000500 | nan | nan | 0.014499 | True |
| thickness_adjusted | log | ico5 | ico4 | two_sided_difference | -0.006403 | -0.018189 | 0.004647 | -0.016285 | 0.002944 | 0.048294 | -0.030182 | 0.127908 | 0.266673 | nan | nan | 1.000000 | False |
| thickness_adjusted | log | ico5 | ico4 | equivalence_margin_0.01 | -0.006403 | -0.018189 | 0.004647 | -0.016285 | 0.002944 | 0.048294 | -0.030182 | 0.127908 | 0.265273 | 0.265273 | 0.002400 | 1.000000 | False |
| thickness_adjusted | log | fsaverage | ico4 | two_sided_difference | -0.001712 | -0.014731 | 0.010640 | -0.012615 | 0.008653 | 0.037967 | -0.045197 | 0.123286 | 0.781522 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | DK | ico4 | two_sided_difference | -0.016564 | -0.059844 | 0.020271 | -0.052248 | 0.014480 | 0.191771 | -0.044923 | 0.448322 | 0.415658 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | Schaefer100 | ico4 | two_sided_difference | -0.010895 | -0.053444 | 0.026136 | -0.046197 | 0.020411 | 0.140142 | -0.100104 | 0.400589 | 0.589341 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | Schaefer200 | ico4 | two_sided_difference | 0.013128 | -0.027794 | 0.049425 | -0.020331 | 0.044503 | -0.025579 | -0.277275 | 0.232241 | 0.502950 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | Schaefer400 | ico4 | two_sided_difference | 0.016861 | -0.019344 | 0.050840 | -0.013159 | 0.045164 | -0.011015 | -0.242493 | 0.223283 | 0.344166 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | ico3 | ico4 | two_sided_difference | -0.044320 | -0.069477 | -0.022881 | -0.064795 | -0.026026 | 0.368003 | 0.208172 | 0.524783 | 0.000300 | nan | nan | 0.009299 | True |
| thickness_adjusted | raw | ico5 | ico4 | two_sided_difference | -0.007592 | -0.018962 | 0.002960 | -0.017045 | 0.001302 | 0.051269 | -0.025146 | 0.129448 | 0.169383 | nan | nan | 1.000000 | False |
| thickness_adjusted | raw | ico5 | ico4 | equivalence_margin_0.01 | -0.007592 | -0.018962 | 0.002960 | -0.017045 | 0.001302 | 0.051269 | -0.025146 | 0.129448 | 0.329967 | 0.329967 | 0.000500 | 1.000000 | False |
| thickness_adjusted | raw | fsaverage | ico4 | two_sided_difference | -0.003093 | -0.015939 | 0.009109 | -0.013702 | 0.006937 | 0.041697 | -0.041963 | 0.125773 | 0.615938 | nan | nan | 1.000000 | False |

## Interpretation and multiplicity

95% and 90% intervals are pointwise percentile intervals. A fixed 32-test Holm family includes 7 two-sided comparisons and 1 ico5-vs-ico4 TOST equivalence test for each transform × covariate analysis. TOST margins were user-confirmed before viewing these results: (−0.01,+0.01) ΔR². Equivalence requires 90% CI strictly inside the margins and Holm-adjusted max(one-sided p values)<0.05; nonsignificance of a difference is insufficient. CI inclusion of zero does not imply equality. Bootstrap p values use centered error tails under the boundary null and plus-one correction.

DK/Schaefer parcel pooling and ico/full column sampling differ in both spatial aggregation and sampling density. “Plateau after ico4” is only supported to the prespecified tolerance for the tested ico4-to-ico5 step if equivalence passes; it does not establish equivalence to every finer scale.

## ico4 diagnostics (descriptive)

| variant | repeats | mae | r2 | delta_r2 |
| --- | --- | --- | --- | --- |
| inner_mae | 20 | 5.540553 | 0.526723 | 0.519502 |
| intercept_only | 20 | 5.579523 | 0.526171 | 0.535884 |
| log_middle | 20 | 5.625310 | 0.508402 | 0.501181 |
| log_pial | 20 | 5.465632 | 0.535272 | 0.528051 |
| log_white | 20 | 6.758773 | 0.337978 | 0.330756 |
| median_imputation | 20 | 5.541420 | 0.526429 | 0.519208 |
| old_alpha | 20 | 5.540729 | 0.526650 | 0.519428 |
| old_split | 1 | 5.476474 | 0.544989 | 0.502292 |
| raw_middle | 20 | 5.488972 | 0.526948 | 0.519727 |
| raw_pial | 20 | 5.367395 | 0.548414 | 0.541193 |
| raw_white | 20 | 6.618037 | 0.357238 | 0.350017 |
| unified_log | 20 | 5.540729 | 0.526650 | 0.519428 |
| unified_log_repeat0 | 1 | 5.641190 | 0.498596 | 0.519258 |
| unified_raw | 20 | 5.380364 | 0.543883 | 0.536662 |
| unified_raw_repeat0 | 1 | 5.504414 | 0.516956 | 0.537618 |

| variant | reference | metric | estimate | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| unified_raw | unified_log | r2_difference | 0.017234 | 0.006224 | 0.028716 |
| unified_raw | unified_log | mae_difference_years | -0.160365 | -0.249673 | -0.077097 |
| unified_log_repeat0 | unified_log | r2_difference | -0.028053 | -0.061532 | 0.000138 |
| unified_log_repeat0 | unified_log | mae_difference_years | 0.100461 | -0.033066 | 0.237062 |
| unified_raw_repeat0 | unified_raw | r2_difference | -0.026927 | -0.060027 | -0.000088 |
| unified_raw_repeat0 | unified_raw | mae_difference_years | 0.124051 | -0.006395 | 0.260303 |
| intercept_only | unified_log | r2_difference | -0.000478 | -0.035404 | 0.032923 |
| intercept_only | unified_log | mae_difference_years | 0.038795 | -0.192942 | 0.279707 |
| old_alpha | unified_log | r2_difference | -0.000000 | -0.000000 | 0.000000 |
| old_alpha | unified_log | mae_difference_years | 0.000000 | -0.000000 | 0.000000 |
| old_split | unified_log_repeat0 | r2_difference | 0.046393 | 0.003411 | 0.103475 |
| old_split | unified_log_repeat0 | mae_difference_years | -0.164716 | -0.371217 | 0.027477 |
| median_imputation | unified_log | r2_difference | -0.000221 | -0.000735 | 0.000280 |
| median_imputation | unified_log | mae_difference_years | 0.000691 | -0.002523 | 0.003971 |
| inner_mae | unified_log | r2_difference | 0.000074 | -0.000029 | 0.000186 |
| inner_mae | unified_log | mae_difference_years | -0.000176 | -0.000943 | 0.000583 |
| raw_pial | log_pial | r2_difference | 0.013142 | 0.001776 | 0.024686 |
| raw_pial | log_pial | mae_difference_years | -0.098237 | -0.188955 | -0.007329 |
| raw_middle | log_middle | r2_difference | 0.018546 | 0.005528 | 0.032026 |
| raw_middle | log_middle | mae_difference_years | -0.136339 | -0.242726 | -0.030284 |
| raw_white | log_white | r2_difference | 0.019261 | 0.004458 | 0.035710 |
| raw_white | log_white | mae_difference_years | -0.140736 | -0.244664 | -0.044771 |

Single-repeat diagnostics report split variability for repeat 0, not a causal benefit of repeating CV. Old-split comparison changes only the split relative to unified repeat 0. Intercept-only changes the covariate baseline too, so compare absolute R² and MAE, not ΔR² across those variants. Each other setting changes alone; effects need not add because settings can interact. Additional one-factor diagnostics isolate median imputation and mean-fold inner MAE selection used by old Fig5. Pial=0–15%, middle=20–80%, white=85–100%; raw-log differences are compared within each identical band. These results can locate an association with boundary depths but cannot establish CSF contamination as its cause.

## Supersession

This unified analysis supersedes the legacy Figure5 age-prediction numbers for manuscript reporting. Historical raw-MD single-split results remain archived for provenance only. This is a new analysis fixed after earlier results were seen, not an original blind preregistration. DK/ico4 log predictions were checked against the existing 20-repeat representation results before release.
