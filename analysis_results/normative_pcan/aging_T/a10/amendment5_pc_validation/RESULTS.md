# Amendment 5 results — post hoc young normative PC2 validation

Plan commits: `ef34757`, then PC3 S1 clarification `2d4b5d2`, each before its relevant run. The frozen A10 files remain unchanged. PC2 and PC3 spin tests are two-sided; the original extension T1w/T2w × outer-minus-inner tests were one-sided. PC2 q values substitute its p values into the original A10 BH families (atlas 64, extension 60, S1 152). Original q values remain frozen. Class means have no test-specific q. Original means use 10⁻³ mm²/s; PC2 means use log-MD projection units. Omnibus estimates are between-class mean squares and likewise have different scales.

| Family | Level | Reference / class | Test | Original estimate | Original q | PC2 estimate | PC2 q |
|---|---|---|---|---:|---:|---:|---:|
| A10 atlas | node | economo | omnibus | 0.272 | 0.829 | 2.100 | 0.333 |
| A10 atlas | node | mesulam | omnibus | 1.076 | 0.064 | 1.122 | 0.945 |
| A10 atlas | node | layer_iv | iv_spearman | 0.173 | 0.249 | 0.112 | 0.384 |
| A10 atlas | node | layer_iv | iv_partial | 0.081 | 0.354 | 0.105 | 0.370 |
| A10 atlas | dk | economo | omnibus | 0.008 | 0.829 | 0.064 | 0.333 |
| A10 atlas | dk | mesulam | omnibus | 0.031 | 0.096 | 0.060 | 0.384 |
| A10 atlas | dk | layer_iv | iv_spearman | 0.511 | 0.249 | 0.440 | 0.333 |
| A10 atlas | dk | layer_iv | iv_partial | 0.338 | 0.316 | 0.370 | 0.333 |
| A10 atlas class | node | economo / agranular | class_mean | 0.115 | — | 0.012 | — |
| A10 atlas class | node | economo / frontal | class_mean | 0.114 | — | -0.012 | — |
| A10 atlas class | node | economo / granular | class_mean | 0.175 | — | 0.121 | — |
| A10 atlas class | node | economo / parietal | class_mean | 0.124 | — | 0.020 | — |
| A10 atlas class | node | economo / polar | class_mean | 0.121 | — | -0.092 | — |
| A10 atlas class | node | mesulam / heteromodal | class_mean | 0.112 | — | -0.012 | — |
| A10 atlas class | node | mesulam / idiotypic | class_mean | 0.163 | — | 0.030 | — |
| A10 atlas class | node | mesulam / paralimbic | class_mean | 0.075 | — | -0.052 | — |
| A10 atlas class | node | mesulam / unimodal | class_mean | 0.122 | — | 0.021 | — |
| A10 atlas class | dk | economo / agranular | class_mean | 0.094 | — | -0.080 | — |
| A10 atlas class | dk | economo / frontal | class_mean | 0.102 | — | -0.020 | — |
| A10 atlas class | dk | economo / granular | class_mean | 0.161 | — | 0.093 | — |
| A10 atlas class | dk | economo / parietal | class_mean | 0.130 | — | 0.013 | — |
| A10 atlas class | dk | economo / polar | class_mean | 0.090 | — | -0.138 | — |
| A10 atlas class | dk | mesulam / heteromodal | class_mean | 0.114 | — | -0.026 | — |
| A10 atlas class | dk | mesulam / idiotypic | class_mean | 0.176 | — | 0.045 | — |
| A10 atlas class | dk | mesulam / paralimbic | class_mean | 0.067 | — | -0.102 | — |
| A10 atlas class | dk | mesulam / unimodal | class_mean | 0.099 | — | -0.003 | — |
| A10 extension | node | hist_g1 | spearman (raw) | 0.192 | 0.524 | 0.151 | 0.680 |
| A10 extension | node | hist_g1 | spearman (thickness_controlled) | 0.097 | 0.821 | 0.183 | 0.247 |
| A10 extension | node | supragranular_share | spearman (raw) | -0.003 | 0.948 | -0.014 | 0.856 |
| A10 extension | node | supragranular_share | spearman (thickness_controlled) | -0.017 | 0.847 | -0.012 | 0.856 |
| A10 extension | node | infragranular_share | spearman (raw) | -0.095 | 0.156 | -0.022 | 0.856 |
| A10 extension | node | infragranular_share | spearman (thickness_controlled) | -0.040 | 0.741 | -0.032 | 0.856 |
| A10 extension | node | supra_infra_ratio | spearman (raw) | 0.056 | 0.468 | 0.008 | 0.900 |
| A10 extension | node | supra_infra_ratio | spearman (thickness_controlled) | 0.018 | 0.847 | 0.015 | 0.856 |
| A10 extension | node | t1w_t2w | spearman (raw) | 0.429 | 0.003 | 0.334 | 0.003 |
| A10 extension | node | t1w_t2w | spearman (thickness_controlled) | 0.330 | 0.003 | 0.388 | 0.003 |
| A10 extension | dk | hist_g1 | spearman (raw) | 0.337 | 0.819 | 0.369 | 0.680 |
| A10 extension | dk | hist_g1 | spearman (thickness_controlled) | 0.137 | 0.847 | 0.278 | 0.680 |
| A10 extension | dk | supragranular_share | spearman (raw) | -0.315 | 0.439 | -0.139 | 0.856 |
| A10 extension | dk | supragranular_share | spearman (thickness_controlled) | -0.303 | 0.396 | -0.109 | 0.856 |
| A10 extension | dk | infragranular_share | spearman (raw) | -0.152 | 0.847 | -0.139 | 0.856 |
| A10 extension | dk | infragranular_share | spearman (thickness_controlled) | 0.036 | 0.948 | -0.045 | 0.908 |
| A10 extension | dk | supra_infra_ratio | spearman (raw) | 0.138 | 0.847 | 0.148 | 0.856 |
| A10 extension | dk | supra_infra_ratio | spearman (thickness_controlled) | -0.018 | 0.948 | 0.071 | 0.856 |
| A10 extension | dk | t1w_t2w | spearman (raw) | 0.740 | 0.015 | 0.713 | 0.011 |
| A10 extension | dk | t1w_t2w | spearman (thickness_controlled) | 0.614 | 0.012 | 0.691 | 0.013 |
| A10 S1 thickness | node | economo | omnibus (outcome_residualized) | 0.131 | 0.896 | 2.319 | 0.261 |
| A10 S1 thickness | node | mesulam | omnibus (outcome_residualized) | 0.433 | 0.206 | 1.748 | 0.840 |
| A10 S1 thickness | node | layer_iv | iv_spearman (outcome_residualized) | 0.089 | 0.450 | 0.144 | 0.320 |
| A10 S1 thickness | node | layer_iv | iv_partial (outcome_residualized) | 0.090 | 0.450 | 0.143 | 0.320 |
| A10 S1 thickness | dk | economo | omnibus (outcome_residualized) | 0.003 | 0.960 | 0.049 | 0.638 |
| A10 S1 thickness | dk | mesulam | omnibus (outcome_residualized) | 0.009 | 0.179 | 0.031 | 0.890 |
| A10 S1 thickness | dk | layer_iv | iv_spearman (outcome_residualized) | 0.239 | 0.638 | 0.277 | 0.514 |
| A10 S1 thickness | dk | layer_iv | iv_partial (outcome_residualized) | 0.240 | 0.594 | 0.286 | 0.420 |
| A10 S1 class | node | economo / agranular | class_mean (outcome_residualized) | 0.004 | — | 0.004 | — |
| A10 S1 class | node | economo / frontal | class_mean (outcome_residualized) | -0.005 | — | -0.013 | — |
| A10 S1 class | node | economo / granular | class_mean (outcome_residualized) | 0.037 | — | 0.134 | — |
| A10 S1 class | node | economo / parietal | class_mean (outcome_residualized) | 0.001 | — | 0.022 | — |
| A10 S1 class | node | economo / polar | class_mean (outcome_residualized) | -0.006 | — | -0.088 | — |
| A10 S1 class | node | mesulam / heteromodal | class_mean (outcome_residualized) | -0.007 | — | -0.014 | — |
| A10 S1 class | node | mesulam / idiotypic | class_mean (outcome_residualized) | 0.027 | — | 0.042 | — |
| A10 S1 class | node | mesulam / paralimbic | class_mean (outcome_residualized) | -0.028 | — | -0.066 | — |
| A10 S1 class | node | mesulam / unimodal | class_mean (outcome_residualized) | 0.003 | — | 0.019 | — |
| A10 S1 class | dk | economo / agranular | class_mean (outcome_residualized) | -0.024 | — | -0.061 | — |
| A10 S1 class | dk | economo / frontal | class_mean (outcome_residualized) | 0.003 | — | 0.019 | — |
| A10 S1 class | dk | economo / granular | class_mean (outcome_residualized) | 0.026 | — | 0.093 | — |
| A10 S1 class | dk | economo / parietal | class_mean (outcome_residualized) | 0.004 | — | 0.023 | — |
| A10 S1 class | dk | economo / polar | class_mean (outcome_residualized) | -0.005 | — | -0.095 | — |
| A10 S1 class | dk | mesulam / heteromodal | class_mean (outcome_residualized) | 0.007 | — | 0.004 | — |
| A10 S1 class | dk | mesulam / idiotypic | class_mean (outcome_residualized) | 0.027 | — | 0.031 | — |
| A10 S1 class | dk | mesulam / paralimbic | class_mean (outcome_residualized) | -0.029 | — | -0.060 | — |
| A10 S1 class | dk | mesulam / unimodal | class_mean (outcome_residualized) | -0.004 | — | 0.031 | — |

Full spin p values are in `original_vs_PC2.csv`. S1 is outcome-map thickness residualization. IV partial also controls template sulc; extension thickness-controlled correlations use residual-rank partial Spearman on young-CN mean local thickness.

## PC3 specificity controls

| Level | Test | Estimate | spin p | q (BH8) |
|---|---|---:|---:|---:|
| node | Mesulam omnibus | 0.424 | 0.5594 | 1.0000 |
| dk | Mesulam omnibus | 0.017 | 0.8462 | 1.0000 |
| node | Mesulam S1 omnibus | 1.135 | 0.7173 | 1.0000 |
| dk | Mesulam S1 omnibus | 0.019 | 1.0000 | 1.0000 |
| node | T1w/T2w (raw) ρ | -0.151 | 0.4528 | 1.0000 |
| node | T1w/T2w (thickness_controlled) ρ | 0.040 | 0.8372 | 1.0000 |
| dk | T1w/T2w (raw) ρ | -0.088 | 0.8071 | 1.0000 |
| dk | T1w/T2w (thickness_controlled) ρ | 0.038 | 0.8774 | 1.0000 |

PC3 Mesulam class means are in `atlas_results.csv`; S1 point class means are in `pc3_mesulam_thickness_s1.csv`. Both figure panels use the same layout and limits after centering each node map and dividing by its node SD; inference uses original units.
