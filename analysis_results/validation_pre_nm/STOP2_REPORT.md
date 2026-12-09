# PRE-NM STOP 2（D0343 待定；N=193）

任务2：五名P2、21深度均满足预设可忽略标准：False；未自动重处理全部P2。
任务3.1：恢复原38项家族，通过判据10/38。
任务3.2：恢复原32项家族，通过判据4/32；完整fsaverage TOST另列描述。
加回两例的敏感性使用195名性别完整CN；任务10已取消。所有任务4–9b仍未启动。

配置 SHA256 `8852a100a22f2653f0b617903daa354114e561403d0e5cb817d5185213b1fa9d`；所有新任务使用同一配置。Pearson r为20次重复分别计算后取平均。CI均为pointwise percentile区间，固定OOF预测下按被试重采样。

## 任务2

N=5；参考SD N=194；配置 `8852a100a22f2653f0b617903daa354114e561403d0e5cb817d5185213b1fa9d`；输出 `task2/all_subject_depth_metrics.csv`。
失败的被试×深度数：14。详细逐被试、逐深度差值/相关/比值见CSV；版本源码结论见 `task2/source_review/GE_readout_comparison.md`。

D0165补充核查见 `task2/D0165_followup/D0165_FOLLOWUP_REPORT.md`：35–100%的14层原判定未通过；差异高度集中于少量下颞/颞极/眶额节点，与新旧掩膜支持变化重合。共同支持子集分析仅描述，不改写原判定；单例H1对比稳定性不代替全组年龄斜率。用户确认没有额外原始DICOM/GE头，读出时间物理真值仍无法确定；FSL一致缩放可抵消的条件与源码证据已单列。

## 任务3.1

N=193；配置 `8852a100a22f2653f0b617903daa354114e561403d0e5cb817d5185213b1fa9d`；输出 `task3/summary/representations/representation_metrics.csv` 与 `original_Holm38_comparisons.csv`。
| analysis | representation | delta_r2 | ci95_low | ci95_high | mae | pearson_r | variance_gate_all_folds | fraction_alpha_final_boundary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-col-full | 0.559843 | 0.481931 | 0.64129 | 5.39886 | 0.751591 | True | 1 |
| primary | R-col-mean | 0.526685 | 0.442095 | 0.61459 | 5.53242 | 0.723363 | True | 0.98 |
| primary | R-col-pca-1 | 0.508786 | 0.426626 | 0.595326 | 5.65969 | 0.714291 | False | 0.97 |
| primary | R-col-pca-2 | 0.556373 | 0.47745 | 0.639334 | 5.39128 | 0.74683 | False | 0.99 |
| primary | R-col-pca-3 | 0.560998 | 0.482095 | 0.642897 | 5.38407 | 0.751435 | True | 1 |
| primary | R-col-pca-4 | 0.560161 | 0.481925 | 0.641736 | 5.39437 | 0.751434 | True | 1 |
| primary | R-col-pca-full | 0.559843 | 0.481931 | 0.64129 | 5.39886 | 0.751591 | True | 1 |
| primary | R-contrast | 0.526727 | 0.439188 | 0.610511 | 5.7012 | 0.720386 | True | 0.99 |
| primary | R-reg-mean | 0.458006 | 0.353726 | 0.557385 | 6.01117 | 0.665163 | True | 0 |
| primary | R-reg-prof | 0.524709 | 0.408553 | 0.625866 | 5.61654 | 0.713486 | True | 0 |
| thickness_adjusted | R-col-full | 0.297125 | 0.220256 | 0.383209 | 5.32602 | 0.750407 | True | 0.99 |
| thickness_adjusted | R-col-mean | 0.257205 | 0.183487 | 0.339657 | 5.53963 | 0.721297 | True | 0.67 |
| thickness_adjusted | R-col-pca-1 | 0.243501 | 0.174381 | 0.322667 | 5.61818 | 0.711996 | False | 0.72 |
| thickness_adjusted | R-col-pca-2 | 0.288363 | 0.212678 | 0.373646 | 5.35588 | 0.743651 | False | 0.99 |
| thickness_adjusted | R-col-pca-3 | 0.297619 | 0.220431 | 0.384508 | 5.31908 | 0.750486 | True | 0.99 |
| thickness_adjusted | R-col-pca-4 | 0.297048 | 0.220154 | 0.383419 | 5.32563 | 0.750246 | True | 0.99 |
| thickness_adjusted | R-col-pca-full | 0.297125 | 0.220256 | 0.383209 | 5.32602 | 0.750407 | True | 0.99 |
| thickness_adjusted | R-contrast | 0.279179 | 0.200746 | 0.364343 | 5.48142 | 0.73746 | True | 0.98 |
| thickness_adjusted | R-reg-mean | 0.211452 | 0.125742 | 0.298554 | 5.78137 | 0.688996 | True | 0 |
| thickness_adjusted | R-reg-prof | 0.273564 | 0.16792 | 0.379118 | 5.4616 | 0.732661 | True | 0 |

| analysis | representation | reference | test | delta_r2_difference | ci95_low | ci95_high | p_raw | p_holm_38 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-reg-prof | R-reg-mean | superiority | 0.0667027 | 0.0145509 | 0.115499 | 0.00669933 | 0.180882 | False |
| primary | R-col-mean | R-reg-mean | superiority | 0.0686793 | 0.0182079 | 0.126894 | 0.00339966 | 0.0951905 | False |
| primary | R-col-full | R-reg-mean | superiority | 0.101837 | 0.0510877 | 0.161749 | 9.999e-05 | 0.00379962 | True |
| primary | R-col-pca-1 | R-reg-mean | superiority | 0.0507799 | -0.00448433 | 0.114114 | 0.0366963 | 1 | False |
| primary | R-col-pca-2 | R-reg-mean | superiority | 0.098367 | 0.0459127 | 0.159064 | 0.00019998 | 1 | False |
| primary | R-col-pca-3 | R-reg-mean | superiority | 0.102992 | 0.0523278 | 0.16307 | 9.999e-05 | 0.00379962 | True |
| primary | R-col-pca-4 | R-reg-mean | superiority | 0.102155 | 0.0514289 | 0.162233 | 9.999e-05 | 0.00379962 | True |
| primary | R-contrast | R-reg-mean | superiority | 0.0687206 | -0.00656416 | 0.147374 | 0.0352965 | 0.811819 | False |
| primary | R-col-mean | R-reg-prof | superiority | 0.00197665 | -0.0595045 | 0.0770425 | 0.477952 | 1 | False |
| primary | R-col-full | R-reg-prof | superiority | 0.0351345 | -0.0164971 | 0.100969 | 0.0959904 | 1 | False |
| primary | R-col-pca-1 | R-reg-prof | superiority | -0.0159228 | -0.0838954 | 0.0671839 | 0.668833 | 1 | False |
| primary | R-col-pca-2 | R-reg-prof | superiority | 0.0316643 | -0.0216215 | 0.099179 | 0.128687 | 1 | False |
| primary | R-col-pca-3 | R-reg-prof | superiority | 0.036289 | -0.0153341 | 0.101824 | 0.0883912 | 1 | False |
| primary | R-col-pca-4 | R-reg-prof | superiority | 0.0354526 | -0.0160749 | 0.101138 | 0.0931907 | 1 | False |
| primary | R-contrast | R-reg-prof | superiority | 0.00201793 | -0.0574953 | 0.074566 | 0.488651 | 1 | False |
| primary | R-col-pca-1 | R-col-full | noninferiority | -0.0510572 | -0.0807211 | -0.0204077 | 0.9961 | 1 | False |
| primary | R-col-pca-2 | R-col-full | noninferiority | -0.00347015 | -0.0112915 | 0.00443241 | 0.0516948 | 1 | False |
| primary | R-col-pca-3 | R-col-full | noninferiority | 0.00115456 | -0.000137672 | 0.00240918 | 9.999e-05 | 0.00379962 | True |
| primary | R-col-pca-4 | R-col-full | noninferiority | 0.000318107 | -0.000220989 | 0.000856995 | 9.999e-05 | 0.00379962 | True |
| thickness_adjusted | R-reg-prof | R-reg-mean | superiority | 0.0621123 | 0.0135976 | 0.106971 | 0.00679932 | 0.180882 | False |
| thickness_adjusted | R-col-mean | R-reg-mean | superiority | 0.0457533 | 0.0052698 | 0.0911402 | 0.0123988 | 0.29757 | False |
| thickness_adjusted | R-col-full | R-reg-mean | superiority | 0.0856732 | 0.0452048 | 0.133611 | 9.999e-05 | 0.00379962 | True |
| thickness_adjusted | R-col-pca-1 | R-reg-mean | superiority | 0.0320489 | -0.0130019 | 0.0820457 | 0.0818918 | 1 | False |
| thickness_adjusted | R-col-pca-2 | R-reg-mean | superiority | 0.0769111 | 0.0348522 | 0.126827 | 0.00019998 | 1 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-mean | superiority | 0.0861672 | 0.0454618 | 0.13436 | 9.999e-05 | 0.00379962 | True |
| thickness_adjusted | R-col-pca-4 | R-reg-mean | superiority | 0.0855961 | 0.0450528 | 0.13356 | 9.999e-05 | 0.00379962 | True |
| thickness_adjusted | R-contrast | R-reg-mean | superiority | 0.0677269 | 0.0118312 | 0.1281 | 0.00839916 | 0.209979 | False |
| thickness_adjusted | R-col-mean | R-reg-prof | superiority | -0.016359 | -0.0740275 | 0.053057 | 0.694731 | 1 | False |
| thickness_adjusted | R-col-full | R-reg-prof | superiority | 0.0235609 | -0.024396 | 0.0833186 | 0.180782 | 1 | False |
| thickness_adjusted | R-col-pca-1 | R-reg-prof | superiority | -0.0300634 | -0.0943639 | 0.045333 | 0.80042 | 1 | False |
| thickness_adjusted | R-col-pca-2 | R-reg-prof | superiority | 0.0147988 | -0.0361905 | 0.0767115 | 0.30187 | 1 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-prof | superiority | 0.0240549 | -0.0240486 | 0.0838428 | 0.175682 | 1 | False |
| thickness_adjusted | R-col-pca-4 | R-reg-prof | superiority | 0.0234838 | -0.0246166 | 0.0832616 | 0.182382 | 1 | False |
| thickness_adjusted | R-contrast | R-reg-prof | superiority | 0.00561458 | -0.0478194 | 0.0676736 | 0.432657 | 1 | False |
| thickness_adjusted | R-col-pca-1 | R-col-full | noninferiority | -0.0536243 | -0.0801173 | -0.0284108 | 0.9998 | 1 | False |
| thickness_adjusted | R-col-pca-2 | R-col-full | noninferiority | -0.00876212 | -0.0166124 | -0.00120904 | 0.379062 | 1 | False |
| thickness_adjusted | R-col-pca-3 | R-col-full | noninferiority | 0.000494025 | -0.000547417 | 0.00157614 | 9.999e-05 | 0.00379962 | True |
| thickness_adjusted | R-col-pca-4 | R-col-full | noninferiority | -7.71214e-05 | -0.00054867 | 0.000391804 | 9.999e-05 | 0.00379962 | True |

## 深度增量与加回敏感性

N=193/195；配置 `8852a100a22f2653f0b617903daa354114e561403d0e5cb817d5185213b1fa9d`；输出 `task3/summary/exploratory_full_PCA3_minus_column_mean.csv`；加回其他比较见 `summary/addback/`。
| cohort | analysis | representation | reference | test | margin | delta_r2_difference | ci95_low | ci95_high | ci90_low | ci90_high | bootstrap_se | p_raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | primary | R-col-full | R-col-mean | superiority | 0 | 0.0331578 | 0.00802943 | 0.0569273 | 0.0123327 | 0.053226 | 0.012378 | 0.00409959 |
| main | primary | R-col-pca-3 | R-col-mean | superiority | 0 | 0.0343124 | 0.00925212 | 0.0578849 | 0.013626 | 0.0543115 | 0.0123213 | 0.00289971 |
| main | thickness_adjusted | R-col-full | R-col-mean | superiority | 0 | 0.0399199 | 0.0194353 | 0.0607772 | 0.0228011 | 0.0572289 | 0.0104668 | 9.999e-05 |
| main | thickness_adjusted | R-col-pca-3 | R-col-mean | superiority | 0 | 0.040414 | 0.0199006 | 0.0612741 | 0.0234364 | 0.057656 | 0.0104414 | 9.999e-05 |
| addback | primary | R-col-full | R-col-mean | superiority | 0 | 0.0292597 | 0.0043526 | 0.0530312 | 0.00817957 | 0.0493546 | 0.0124145 | 0.0115988 |
| addback | primary | R-col-pca-3 | R-col-mean | superiority | 0 | 0.0305518 | 0.00562835 | 0.054139 | 0.00951223 | 0.0505053 | 0.0123608 | 0.00909909 |
| addback | thickness_adjusted | R-col-full | R-col-mean | superiority | 0 | 0.0394613 | 0.018727 | 0.0608173 | 0.0219774 | 0.0571262 | 0.0107708 | 0.00049995 |
| addback | thickness_adjusted | R-col-pca-3 | R-col-mean | superiority | 0 | 0.0400061 | 0.0192306 | 0.061362 | 0.022619 | 0.0576439 | 0.0107467 | 0.00049995 |

| cohort | model | n_subjects | n_fixed_mask_nodes | beta_age_per_decade_raw_MD | ci95_low_raw_MD | ci95_high_raw_MD | beta_age_in_1e3_MD | ci95_low_in_1e3_MD | ci95_high_in_1e3_MD | p_HC3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | A | 193 | 4517 | 1.77973e-05 | 1.43886e-05 | 2.12061e-05 | 0.0177973 | 0.0143886 | 0.0212061 | 1.40818e-24 |
| main | B | 193 | 4517 | 7.70827e-06 | 5.01935e-06 | 1.03972e-05 | 0.00770827 | 0.00501935 | 0.0103972 | 1.92525e-08 |
| addback | A | 195 | 4517 | 1.78054e-05 | 1.43729e-05 | 2.12379e-05 | 0.0178054 | 0.0143729 | 0.0212379 | 2.78813e-24 |
| addback | B | 195 | 4517 | 7.80989e-06 | 5.19241e-06 | 1.04274e-05 | 0.00780989 | 0.00519241 | 0.0104274 | 4.97435e-09 |

## 任务3.2与描述性补充

N=193；配置 `8852a100a22f2653f0b617903daa354114e561403d0e5cb817d5185213b1fa9d`；输出 `summary/spatial/`、`supplementary_parcel_patch_vs_ico4_descriptive.csv`。
| analysis | transform | representation | n_subjects | delta_r2 | ci95_low | ci95_high | mae | pearson_r | variance_gate_all_folds | fraction_alpha_final_boundary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | 193 | 0.524709 | 0.408553 | 0.625866 | 5.61654 | 0.713486 | True | 0 |
| primary | log | Schaefer100 | 193 | 0.546445 | 0.445646 | 0.639368 | 5.47158 | 0.728139 | True | 0 |
| primary | log | Schaefer200 | 193 | 0.567962 | 0.470325 | 0.658072 | 5.38742 | 0.743 | True | 0 |
| primary | log | Schaefer400 | 193 | 0.588978 | 0.494629 | 0.676749 | 5.26718 | 0.75702 | True | 0.01 |
| primary | log | fsaverage | 193 | 0.55277 | 0.474064 | 0.633608 | 5.48973 | 0.748719 | True | 1 |
| primary | log | ico3 | 193 | 0.496803 | 0.410874 | 0.58207 | 5.83214 | 0.698331 | True | 0.48 |
| primary | log | ico4 | 193 | 0.559843 | 0.481931 | 0.64129 | 5.39886 | 0.751591 | True | 1 |
| primary | log | ico5 | 193 | 0.55296 | 0.474132 | 0.634325 | 5.46535 | 0.748414 | True | 1 |
| primary | raw | DK | 193 | 0.544794 | 0.438844 | 0.641113 | 5.45632 | 0.727275 | True | 0 |
| primary | raw | Schaefer100 | 193 | 0.557169 | 0.458218 | 0.649625 | 5.38069 | 0.735448 | True | 0 |
| primary | raw | Schaefer200 | 193 | 0.577189 | 0.482598 | 0.665437 | 5.29495 | 0.749273 | True | 0 |
| primary | raw | Schaefer400 | 193 | 0.592848 | 0.501126 | 0.678347 | 5.21236 | 0.759525 | True | 0.01 |
| primary | raw | fsaverage | 193 | 0.569326 | 0.489229 | 0.651935 | 5.3189 | 0.754234 | True | 1 |
| primary | raw | ico3 | 193 | 0.512161 | 0.424339 | 0.600186 | 5.68413 | 0.707368 | True | 0.3 |
| primary | raw | ico4 | 193 | 0.575536 | 0.495373 | 0.658408 | 5.23946 | 0.756945 | True | 0.99 |
| primary | raw | ico5 | 193 | 0.569285 | 0.488882 | 0.652986 | 5.29615 | 0.7538 | True | 1 |
| thickness_adjusted | log | DK | 193 | 0.273564 | 0.16792 | 0.379118 | 5.4616 | 0.732661 | True | 0 |
| thickness_adjusted | log | Schaefer100 | 193 | 0.294009 | 0.196921 | 0.394965 | 5.34068 | 0.745607 | True | 0 |
| thickness_adjusted | log | Schaefer200 | 193 | 0.309998 | 0.21138 | 0.414188 | 5.2488 | 0.75646 | True | 0 |
| thickness_adjusted | log | Schaefer400 | 193 | 0.320946 | 0.221354 | 0.426349 | 5.23705 | 0.763754 | True | 0.01 |
| thickness_adjusted | log | fsaverage | 193 | 0.291163 | 0.215249 | 0.375564 | 5.38927 | 0.747053 | True | 1 |
| thickness_adjusted | log | ico3 | 193 | 0.244575 | 0.168143 | 0.330621 | 5.73094 | 0.712322 | True | 0.27 |
| thickness_adjusted | log | ico4 | 193 | 0.297125 | 0.220256 | 0.383209 | 5.32602 | 0.750407 | True | 0.99 |
| thickness_adjusted | log | ico5 | 193 | 0.289439 | 0.213044 | 0.374516 | 5.38757 | 0.745659 | True | 1 |
| thickness_adjusted | raw | DK | 193 | 0.285837 | 0.180476 | 0.391748 | 5.3526 | 0.740946 | True | 0 |
| thickness_adjusted | raw | Schaefer100 | 193 | 0.295354 | 0.197832 | 0.397455 | 5.30833 | 0.746559 | True | 0 |
| thickness_adjusted | raw | Schaefer200 | 193 | 0.316159 | 0.216828 | 0.421539 | 5.20593 | 0.760533 | True | 0 |
| thickness_adjusted | raw | Schaefer400 | 193 | 0.327163 | 0.229149 | 0.43346 | 5.1803 | 0.767689 | True | 0 |
| thickness_adjusted | raw | fsaverage | 193 | 0.299864 | 0.221549 | 0.386592 | 5.28513 | 0.751916 | True | 0.99 |
| thickness_adjusted | raw | ico3 | 193 | 0.254685 | 0.177039 | 0.341725 | 5.62675 | 0.719112 | True | 0.24 |
| thickness_adjusted | raw | ico4 | 193 | 0.306882 | 0.227898 | 0.396085 | 5.21729 | 0.756146 | True | 0.99 |
| thickness_adjusted | raw | ico5 | 193 | 0.298226 | 0.219804 | 0.385798 | 5.28233 | 0.750626 | True | 0.98 |

| analysis | transform | representation | reference | test | margin | delta_r2_difference | ci95_low | ci95_high | ci90_low | ci90_high | bootstrap_se | p_raw | p_holm_32 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | DK | ico4 | two_sided_difference | 0 | -0.0351345 | -0.100969 | 0.0164971 | -0.0882253 | 0.00849167 | 0.0297427 | 0.224078 | 1 | False |
| primary | log | Schaefer100 | ico4 | two_sided_difference | 0 | -0.0133981 | -0.0618392 | 0.02755 | -0.0530901 | 0.0216498 | 0.0228353 | 0.557444 | 1 | False |
| primary | log | Schaefer200 | ico4 | two_sided_difference | 0 | 0.00811888 | -0.0404629 | 0.0501178 | -0.0320465 | 0.0438577 | 0.0231486 | 0.723528 | 1 | False |
| primary | log | Schaefer400 | ico4 | two_sided_difference | 0 | 0.0291346 | -0.0215313 | 0.0726769 | -0.0122884 | 0.0659588 | 0.0238404 | 0.217678 | 1 | False |
| primary | log | ico3 | ico4 | two_sided_difference | 0 | -0.0630397 | -0.0935634 | -0.0363679 | -0.0884326 | -0.0404929 | 0.0146084 | 9.999e-05 | 0.00319968 | True |
| primary | log | ico5 | ico4 | two_sided_difference | 0 | -0.00688264 | -0.0177573 | 0.0039031 | -0.0159519 | 0.00211686 | 0.00550889 | 0.209079 | 1 | False |
| primary | log | ico5 | ico4 | equivalence | 0 | -0.00688264 | -0.0177573 | 0.0039031 | -0.0159519 | 0.00211686 | 0.00550889 | 0.285571 | 1 | False |
| primary | log | fsaverage | ico4 | two_sided_difference | 0 | -0.00707314 | -0.0181014 | 0.00372592 | -0.0162451 | 0.00205024 | 0.00557032 | 0.20398 | 1 | False |
| thickness_adjusted | log | DK | ico4 | two_sided_difference | 0 | -0.0235609 | -0.0833186 | 0.024396 | -0.0728783 | 0.0171324 | 0.0275101 | 0.380262 | 1 | False |
| thickness_adjusted | log | Schaefer100 | ico4 | two_sided_difference | 0 | -0.00311639 | -0.0458503 | 0.0342511 | -0.0385698 | 0.028658 | 0.0206512 | 0.879712 | 1 | False |
| thickness_adjusted | log | Schaefer200 | ico4 | two_sided_difference | 0 | 0.0128732 | -0.031614 | 0.0531857 | -0.0246001 | 0.0467276 | 0.0217631 | 0.553945 | 1 | False |
| thickness_adjusted | log | Schaefer400 | ico4 | two_sided_difference | 0 | 0.0238211 | -0.0217953 | 0.064798 | -0.0143202 | 0.058545 | 0.0223215 | 0.285571 | 1 | False |
| thickness_adjusted | log | ico3 | ico4 | two_sided_difference | 0 | -0.0525496 | -0.078485 | -0.029786 | -0.0743609 | -0.033398 | 0.0124545 | 0.00029997 | 0.00869913 | True |
| thickness_adjusted | log | ico5 | ico4 | two_sided_difference | 0 | -0.00768626 | -0.018685 | 0.00291372 | -0.0168881 | 0.00121105 | 0.00548629 | 0.159484 | 1 | False |
| thickness_adjusted | log | ico5 | ico4 | equivalence | 0 | -0.00768626 | -0.018685 | 0.00291372 | -0.0168881 | 0.00121105 | 0.00548629 | 0.340766 | 1 | False |
| thickness_adjusted | log | fsaverage | ico4 | two_sided_difference | 0 | -0.00596188 | -0.0174897 | 0.00505626 | -0.0156365 | 0.00333967 | 0.00577285 | 0.30027 | 1 | False |
| primary | raw | DK | ico4 | two_sided_difference | 0 | -0.0307425 | -0.0838697 | 0.011811 | -0.0737821 | 0.00516815 | 0.0241935 | 0.194081 | 1 | False |
| primary | raw | Schaefer100 | ico4 | two_sided_difference | 0 | -0.0183679 | -0.0607392 | 0.0176626 | -0.0530261 | 0.0121286 | 0.0200612 | 0.354065 | 1 | False |
| primary | raw | Schaefer200 | ico4 | two_sided_difference | 0 | 0.00165219 | -0.0427285 | 0.0399169 | -0.0349565 | 0.0342493 | 0.0209994 | 0.937006 | 1 | False |
| primary | raw | Schaefer400 | ico4 | two_sided_difference | 0 | 0.0173112 | -0.0268918 | 0.0553323 | -0.0189388 | 0.0496997 | 0.0209901 | 0.40026 | 1 | False |
| primary | raw | ico3 | ico4 | two_sided_difference | 0 | -0.063375 | -0.0905577 | -0.0394352 | -0.0860092 | -0.0429667 | 0.0131399 | 9.999e-05 | 0.00319968 | True |
| primary | raw | ico5 | ico4 | two_sided_difference | 0 | -0.00625104 | -0.0168756 | 0.0040949 | -0.0150675 | 0.00256427 | 0.00533211 | 0.238776 | 1 | False |
| primary | raw | ico5 | ico4 | equivalence | 0 | -0.00625104 | -0.0168756 | 0.0040949 | -0.0150675 | 0.00256427 | 0.00533211 | 0.239176 | 1 | False |
| primary | raw | fsaverage | ico4 | two_sided_difference | 0 | -0.0062107 | -0.0172993 | 0.00466922 | -0.0155399 | 0.00285289 | 0.00559854 | 0.265873 | 1 | False |
| thickness_adjusted | raw | DK | ico4 | two_sided_difference | 0 | -0.0210456 | -0.0755452 | 0.0224422 | -0.0654449 | 0.0164819 | 0.0250194 | 0.390561 | 1 | False |
| thickness_adjusted | raw | Schaefer100 | ico4 | two_sided_difference | 0 | -0.0115288 | -0.0515464 | 0.023375 | -0.0447405 | 0.0179438 | 0.0192141 | 0.547545 | 1 | False |
| thickness_adjusted | raw | Schaefer200 | ico4 | two_sided_difference | 0 | 0.00927614 | -0.0328281 | 0.0468681 | -0.0258881 | 0.0416666 | 0.0205022 | 0.653735 | 1 | False |
| thickness_adjusted | raw | Schaefer400 | ico4 | two_sided_difference | 0 | 0.0202809 | -0.0213892 | 0.0584236 | -0.0145324 | 0.0524944 | 0.0205834 | 0.330267 | 1 | False |
| thickness_adjusted | raw | ico3 | ico4 | two_sided_difference | 0 | -0.0521973 | -0.0772618 | -0.0303384 | -0.0730539 | -0.0334815 | 0.0119957 | 9.999e-05 | 0.00319968 | True |
| thickness_adjusted | raw | ico5 | ico4 | two_sided_difference | 0 | -0.00865642 | -0.0192524 | 0.00176375 | -0.0176669 | 6.89976e-05 | 0.00538073 | 0.107789 | 1 | False |
| thickness_adjusted | raw | ico5 | ico4 | equivalence | 0 | -0.00865642 | -0.0192524 | 0.00176375 | -0.0176669 | 6.89976e-05 | 0.00538073 | 0.40136 | 1 | False |
| thickness_adjusted | raw | fsaverage | ico4 | two_sided_difference | 0 | -0.00701858 | -0.0185822 | 0.00416109 | -0.0168134 | 0.00235725 | 0.00584129 | 0.232377 | 1 | False |

| analysis | transform | representation | reference | test | margin | delta_r2_difference | ci95_low | ci95_high | ci90_low | ci90_high | bootstrap_se | p_raw | CI90_within_margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | log | fsaverage | ico4 | equivalence | 0 | -0.00707314 | -0.0181014 | 0.00372592 | -0.0162451 | 0.00205024 | 0.00557032 | 0.30217 | False |
| thickness_adjusted | log | fsaverage | ico4 | equivalence | 0 | -0.00596188 | -0.0174897 | 0.00505626 | -0.0156365 | 0.00333967 | 0.00577285 | 0.247175 | False |
| primary | raw | fsaverage | ico4 | equivalence | 0 | -0.0062107 | -0.0172993 | 0.00466922 | -0.0155399 | 0.00285289 | 0.00559854 | 0.249575 | False |
| thickness_adjusted | raw | fsaverage | ico4 | equivalence | 0 | -0.00701858 | -0.0185822 | 0.00416109 | -0.0168134 | 0.00235725 | 0.00584129 | 0.30377 | False |

## 与196人版本的差异来源

N=193 vs196；配置 `8852a100a22f2653f0b617903daa354114e561403d0e5cb817d5185213b1fa9d`；逐项新旧数值见 `representations_comparison_with_CN196.csv` 和 `spatial_comparison_with_CN196.csv`。
人数变化、无效性别修正、协议移出主分析、年龄分层拆分、α自适应网格同时发生变化。不能把某项数值变化单独归因于人数或某一设置；旧单项诊断仅供背景，不冒充当前配置的因果分解。DK/Schaefer和patch的空间聚合方式不同于点采样，不能把差异单独解释为采样密度。
任务3.1使用原单侧percentile尾概率；任务3.2差异检验使用原双侧bootstrap误差尾概率。原ico5等价检验保留在32项族；新增完整fsaverage TOST只作描述，未加入该族。
若任务2不满足可忽略阈值，不重处理全部P2，也不据此修改当前判定；在STOP2等待用户决定。

## STOP 2

已按用户要求停止。未启动局部厚度调整、MDE、配准扰动、其他图表重新计算或任何认知/诊断下游分析。等待用户确认后才能继续。
