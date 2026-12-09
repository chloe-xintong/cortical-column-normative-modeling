# Depth dimension series

深度维度序列为描述性分析，在查看结果之前设定。表征：列均值；PCA-1、PCA-2、PCA-3（训练折内估计）；等距 6 个深度点（深度索引 0、4、8、12、16、20）；完整 21 点。设定与统一配置的表征比较完全相同（193 名 CN，log MD，协变量为性别和覆盖率，协议不作为协变量；外层 5 折 × 20 次重复，内层 5 折选 α）。分两个版本：主分析，以及加入全脑平均厚度作为不惩罚协变量。只报告 ΔR²、配对差值及 95% CI，不报告 p 值，不用于任何判定。

## Reproduction check

R6 full-column primary OOF (20 repeats): maximum absolute difference 5.68e-13 across 193 subjects; threshold < 1e-8: passed.
Recomputed primary full-column pooled delta R² 0.559843; stored R6 0.559843 (same to six decimal places).
Thickness adjusted full-column pooled delta R² from stored OOF: 0.297125.
Pooled R6 values were recomputed from its fixed OOF files and checked against the stored representation metrics.

## Results

| version            | representation   |   n_depth_features |   delta_r2 |   ci_low |   ci_high | below_variance_threshold   |   alpha_at_grid_edge_fraction |
|:-------------------|:-----------------|-------------------:|-----------:|---------:|----------:|:---------------------------|------------------------------:|
| primary            | col-mean         |                  1 |   0.526685 | 0.442095 |  0.61459  | False                      |                          0.98 |
| primary            | col-pca-1        |                  1 |   0.508786 | 0.426626 |  0.595326 | True                       |                          0.97 |
| primary            | col-pca-2        |                  2 |   0.556373 | 0.47745  |  0.639334 | True                       |                          0.99 |
| primary            | col-pca-3        |                  3 |   0.560998 | 0.482095 |  0.642897 | False                      |                          1    |
| primary            | col-pts-6        |                  6 |   0.564359 | 0.484875 |  0.646466 | False                      |                          1    |
| primary            | col-full         |                 21 |   0.559843 | 0.481931 |  0.64129  | False                      |                          1    |
| thickness_adjusted | col-mean         |                  1 |   0.257205 | 0.183487 |  0.339657 | False                      |                          0.67 |
| thickness_adjusted | col-pca-1        |                  1 |   0.243501 | 0.174381 |  0.322667 | True                       |                          0.72 |
| thickness_adjusted | col-pca-2        |                  2 |   0.288363 | 0.212678 |  0.373646 | True                       |                          0.99 |
| thickness_adjusted | col-pca-3        |                  3 |   0.297619 | 0.220431 |  0.384508 | False                      |                          0.99 |
| thickness_adjusted | col-pts-6        |                  6 |   0.305182 | 0.226077 |  0.393688 | False                      |                          0.99 |
| thickness_adjusted | col-full         |                 21 |   0.297125 | 0.220256 |  0.383209 | False                      |                          0.99 |

## Paired differences

| version            | representation   | reference   |      diff |    ci_low |   ci_high |
|:-------------------|:-----------------|:------------|----------:|----------:|----------:|
| primary            | col-mean         | col-mean    |  0        |  0        |  0        |
| primary            | col-mean         | col-full    | -0.033158 | -0.056927 | -0.008029 |
| primary            | col-pca-1        | col-mean    | -0.017899 | -0.030936 | -0.004783 |
| primary            | col-pca-1        | col-full    | -0.051057 | -0.080721 | -0.020408 |
| primary            | col-pca-2        | col-mean    |  0.029688 |  0.004601 |  0.053159 |
| primary            | col-pca-2        | col-full    | -0.00347  | -0.011292 |  0.004432 |
| primary            | col-pca-3        | col-mean    |  0.034312 |  0.009252 |  0.057885 |
| primary            | col-pca-3        | col-full    |  0.001155 | -0.000138 |  0.002409 |
| primary            | col-pts-6        | col-mean    |  0.037674 |  0.008916 |  0.064667 |
| primary            | col-pts-6        | col-full    |  0.004516 | -0.001803 |  0.010203 |
| primary            | col-full         | col-mean    |  0.033158 |  0.008029 |  0.056927 |
| primary            | col-full         | col-full    |  0        |  0        |  0        |
| thickness_adjusted | col-mean         | col-mean    |  0        |  0        |  0        |
| thickness_adjusted | col-mean         | col-full    | -0.03992  | -0.060777 | -0.019435 |
| thickness_adjusted | col-pca-1        | col-mean    | -0.013704 | -0.025893 | -0.002088 |
| thickness_adjusted | col-pca-1        | col-full    | -0.053624 | -0.080117 | -0.028411 |
| thickness_adjusted | col-pca-2        | col-mean    |  0.031158 |  0.011627 |  0.050521 |
| thickness_adjusted | col-pca-2        | col-full    | -0.008762 | -0.016612 | -0.001209 |
| thickness_adjusted | col-pca-3        | col-mean    |  0.040414 |  0.019901 |  0.061274 |
| thickness_adjusted | col-pca-3        | col-full    |  0.000494 | -0.000547 |  0.001576 |
| thickness_adjusted | col-pts-6        | col-mean    |  0.047977 |  0.024103 |  0.072217 |
| thickness_adjusted | col-pts-6        | col-full    |  0.008057 |  0.002528 |  0.013571 |
| thickness_adjusted | col-full         | col-mean    |  0.03992  |  0.019435 |  0.060777 |
| thickness_adjusted | col-full         | col-full    |  0        |  0        |  0        |

Intervals use 10,000 paired subject bootstrap draws with seed 20261202; losses are averaged across 20 repeats before resampling. No p values are calculated.
