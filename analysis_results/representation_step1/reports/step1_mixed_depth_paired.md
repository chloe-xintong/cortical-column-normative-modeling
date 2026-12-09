# 混合深度年龄预测：配对 ΔR² 差值

R-contrast 使用 20–80%，其他表征使用 0–100% 的 21 层；196 名 CN、20 次重复五折的既有 OOF 预测。已逐被试及重复核对年龄、外层折和协变量基线预测一致，并复现混合深度表中全部边际 ΔR² 及其 CI。

差值定义为 ΔR²(X) − ΔR²(reference)，正值有利于 X。每名被试先平均 20 次 OOF 平方损失，再按被试共同重采样 10,000 次（seed=20261202），每次重算年龄方差；不平均预测后再算损失，不把重复预测或折当独立样本。

## 主分析：相对区域均值

| representation | delta_r2_difference | ci_low | ci_high | eligible | p_holm_38 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- |
| R-reg-prof | 0.06326 | 0.01045 | 0.11264 | True | 0.23498 | False |
| R-col-mean | 0.08899 | 0.04056 | 0.14780 | True | 0.00680 | True |
| R-col-full | 0.10282 | 0.03750 | 0.17155 | True | 0.03960 | True |
| R-col-pca-1 | 0.06819 | 0.01615 | 0.13093 | False | 1.00000 | False |
| R-col-pca-2 | 0.10013 | 0.03337 | 0.17102 | False | 1.00000 | False |
| R-col-pca-3 | 0.10349 | 0.03740 | 0.17291 | True | 0.04960 | True |
| R-col-pca-4 | 0.10280 | 0.03687 | 0.17192 | True | 0.04800 | True |
| R-contrast | 0.05834 | -0.05329 | 0.15891 | True | 1.00000 | False |

PCA-full（21）是恒等性控制，不新增假设检验；其相对区域均值的点估计及区间等同完整列。

## 主分析：PCA 相对完整列的非劣效

| representation | delta_r2_difference | ci_low | ci_high | eligible | p_holm_38 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- |
| R-col-pca-1 | -0.03462 | -0.07309 | 0.00973 | False | 1.00000 | False |
| R-col-pca-2 | -0.00268 | -0.00982 | 0.00447 | False | 1.00000 | False |
| R-col-pca-3 | 0.00067 | -0.00074 | 0.00202 | True | 0.00380 | True |
| R-col-pca-4 | -0.00002 | -0.00074 | 0.00061 | True | 0.00380 | True |

非劣效边界为 −0.01。criterion_passed 要求全部训练折方差门槛通过、pointwise 95% CI 下限 > −0.01 且 Holm p < 0.05。PCA-1、PCA-2 仅描述，保留校正槽位并输入 p=1。PCA-full 与完整列的最大逐次预测差为 0。

## 推断范围与校正

CI 为逐比较的 percentile 95% 区间，并非 Holm 同时置信区间。Holm 对一个固定 38 项家族校正：每种分析 8 项相对区域均值、7 项相对区域 profile、4 项 PCA 非劣效，包含厚度敏感性；完整结果见 CSV。优越性为单侧 >0；非劣效为单侧 >−0.01。p 值采用同一组 bootstrap 差值的单侧 percentile 下尾概率：(1 + 次数[差值 ≤ 边界]) / 10001。它与 CI 使用同一重采样分布，是近似 bootstrap 尾概率，并非居中零假设 bootstrap、置换检验或校正 t 检验。此前“居中零假设”文字说明不准确：代码两侧减去同一估计量会抵消，本次修正说明，数值不变。旧脚本的反射上尾结果未移植至本表。

该混合深度比较是在结果已见后按用户请求扩展。保留既有边界、方差门槛和 38 项校正规则，不将它称为原始盲预注册。固定 OOF bootstrap 条件于现有训练结果和拆分，未重训，不能涵盖重新抽取训练集并重训的全部不确定性。

## 区域 profile 对照及厚度敏感性

| analysis | representation | reference | test | margin | delta_r2_difference | ci_low | ci_high | eligible | p_bootstrap | p_holm_input | p_holm_38 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-reg-prof | R-reg-mean | superiority | 0.00000 | 0.06326 | 0.01045 | 0.11264 | True | 0.00940 | 0.00940 | 0.23498 | False |
| primary | R-col-mean | R-reg-mean | superiority | 0.00000 | 0.08899 | 0.04056 | 0.14780 | True | 0.00020 | 0.00020 | 0.00680 | True |
| primary | R-col-full | R-reg-mean | superiority | 0.00000 | 0.10282 | 0.03750 | 0.17155 | True | 0.00120 | 0.00120 | 0.03960 | True |
| primary | R-col-pca-1 | R-reg-mean | superiority | 0.00000 | 0.06819 | 0.01615 | 0.13093 | False | 0.00540 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-2 | R-reg-mean | superiority | 0.00000 | 0.10013 | 0.03337 | 0.17102 | False | 0.00280 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-3 | R-reg-mean | superiority | 0.00000 | 0.10349 | 0.03740 | 0.17291 | True | 0.00160 | 0.00160 | 0.04960 | True |
| primary | R-col-pca-4 | R-reg-mean | superiority | 0.00000 | 0.10280 | 0.03687 | 0.17192 | True | 0.00150 | 0.00150 | 0.04800 | True |
| primary | R-contrast | R-reg-mean | superiority | 0.00000 | 0.05834 | -0.05329 | 0.15891 | True | 0.13679 | 0.13679 | 1.00000 | False |
| primary | R-col-mean | R-reg-prof | superiority | 0.00000 | 0.02574 | -0.03279 | 0.09760 | True | 0.20588 | 0.20588 | 1.00000 | False |
| primary | R-col-full | R-reg-prof | superiority | 0.00000 | 0.03956 | -0.00918 | 0.10230 | True | 0.06309 | 0.06309 | 1.00000 | False |
| primary | R-col-pca-1 | R-reg-prof | superiority | 0.00000 | 0.00494 | -0.06064 | 0.08296 | False | 0.45675 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-2 | R-reg-prof | superiority | 0.00000 | 0.03688 | -0.01416 | 0.10174 | False | 0.08649 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | 0.04023 | -0.00895 | 0.10335 | True | 0.06059 | 0.06059 | 1.00000 | False |
| primary | R-col-pca-4 | R-reg-prof | superiority | 0.00000 | 0.03954 | -0.00942 | 0.10248 | True | 0.06369 | 0.06369 | 1.00000 | False |
| primary | R-contrast | R-reg-prof | superiority | 0.00000 | -0.00492 | -0.08731 | 0.07680 | True | 0.53545 | 0.53545 | 1.00000 | False |
| primary | R-col-pca-1 | R-col-full | noninferiority | -0.01000 | -0.03462 | -0.07309 | 0.00973 | False | 0.87701 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-2 | R-col-full | noninferiority | -0.01000 | -0.00268 | -0.00982 | 0.00447 | False | 0.02240 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-3 | R-col-full | noninferiority | -0.01000 | 0.00067 | -0.00074 | 0.00202 | True | 0.00010 | 0.00010 | 0.00380 | True |
| primary | R-col-pca-4 | R-col-full | noninferiority | -0.01000 | -0.00002 | -0.00074 | 0.00061 | True | 0.00010 | 0.00010 | 0.00380 | True |
| thickness_adjusted | R-reg-prof | R-reg-mean | superiority | 0.00000 | 0.06324 | 0.01552 | 0.10906 | True | 0.00500 | 0.00500 | 0.12999 | False |
| thickness_adjusted | R-col-mean | R-reg-mean | superiority | 0.00000 | 0.05537 | 0.01527 | 0.10314 | True | 0.00360 | 0.00360 | 0.09719 | False |
| thickness_adjusted | R-col-full | R-reg-mean | superiority | 0.00000 | 0.08138 | 0.02606 | 0.13959 | True | 0.00230 | 0.00230 | 0.06899 | False |
| thickness_adjusted | R-col-pca-1 | R-reg-mean | superiority | 0.00000 | 0.04014 | -0.00429 | 0.09126 | False | 0.03800 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-2 | R-reg-mean | superiority | 0.00000 | 0.07327 | 0.01701 | 0.13152 | False | 0.00600 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-mean | superiority | 0.00000 | 0.08125 | 0.02537 | 0.13969 | True | 0.00240 | 0.00240 | 0.06899 | False |
| thickness_adjusted | R-col-pca-4 | R-reg-mean | superiority | 0.00000 | 0.08106 | 0.02548 | 0.13937 | True | 0.00230 | 0.00230 | 0.06899 | False |
| thickness_adjusted | R-contrast | R-reg-mean | superiority | 0.00000 | 0.05520 | -0.02805 | 0.13069 | True | 0.09009 | 0.09009 | 1.00000 | False |
| thickness_adjusted | R-col-mean | R-reg-prof | superiority | 0.00000 | -0.00787 | -0.05733 | 0.04784 | True | 0.62114 | 0.62114 | 1.00000 | False |
| thickness_adjusted | R-col-full | R-reg-prof | superiority | 0.00000 | 0.01815 | -0.02410 | 0.06955 | True | 0.21068 | 0.21068 | 1.00000 | False |
| thickness_adjusted | R-col-pca-1 | R-reg-prof | superiority | 0.00000 | -0.02310 | -0.07895 | 0.03893 | False | 0.78092 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-2 | R-reg-prof | superiority | 0.00000 | 0.01004 | -0.03542 | 0.06411 | False | 0.34227 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | 0.01802 | -0.02462 | 0.06995 | True | 0.21388 | 0.21388 | 1.00000 | False |
| thickness_adjusted | R-col-pca-4 | R-reg-prof | superiority | 0.00000 | 0.01782 | -0.02471 | 0.06952 | True | 0.21638 | 0.21638 | 1.00000 | False |
| thickness_adjusted | R-contrast | R-reg-prof | superiority | 0.00000 | -0.00804 | -0.06769 | 0.05279 | True | 0.59314 | 0.59314 | 1.00000 | False |
| thickness_adjusted | R-col-pca-1 | R-col-full | noninferiority | -0.01000 | -0.04125 | -0.07304 | -0.00603 | False | 0.96150 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-2 | R-col-full | noninferiority | -0.01000 | -0.00811 | -0.01520 | -0.00136 | False | 0.29257 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-3 | R-col-full | noninferiority | -0.01000 | -0.00013 | -0.00124 | 0.00095 | True | 0.00010 | 0.00010 | 0.00380 | True |
| thickness_adjusted | R-col-pca-4 | R-col-full | noninferiority | -0.01000 | -0.00033 | -0.00091 | 0.00019 | True | 0.00010 | 0.00010 | 0.00380 | True |
