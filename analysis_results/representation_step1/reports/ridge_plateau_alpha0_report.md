# 全部折的低 alpha 平台检查与最小范数对照

本次为诊断性对照，保留原 20–80% 深度、196 人、10 个表征及全部拆分。原 Ridge 主分析和 Holm38 推断不改写，不根据测试结果重新选择 α 或表征。

## 1 做了什么
- 检查 20 次重复、两个协变量设定；每个设定、每个表征覆盖 100 次外层和 500 次内层拟合，共 12,000 个拟合诊断。
- 低 α 区间固定为 10⁻⁶–10⁻³ 的 7 个值，逐折比较 MSE 与预测变化。
- α=0 使用协变量正交补内的 Moore–Penrose 伪逆，不在正 α 公式中除以 0。
- 伪逆截断为 n_train×机器精度×最大特征值，另检查 0.1、10、100 倍截断时的秩。
- 用直接特征设计的 SVD 最小范数解独立验证；所有控制重复 OOF 并按被试配对 bootstrap 10,000 次。

## 2 全部折平台结果

| analysis | representation | n_outer_folds | pooled_plateau_fraction | alpha0_competitive_fraction | worst_alpha0_relative_gap_to_best | max_inner_zero_floor_prediction_difference_years | original_floor_selected_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-col-full | 100 | 1 | 1 | -2.416e-13 | 2.556e-10 | 1 |
| primary | R-col-mean | 100 | 1 | 0.94 | 0.00231606 | 3.942e-09 | 0.94 |
| primary | R-col-pca-1 | 100 | 1 | 0.93 | 0.00252543 | 3.775e-10 | 0.93 |
| primary | R-col-pca-2 | 100 | 1 | 1 | -2.368e-14 | 2.724e-10 | 1 |
| primary | R-col-pca-3 | 100 | 1 | 1 | -1.894e-13 | 2.591e-10 | 1 |
| primary | R-col-pca-4 | 100 | 1 | 1 | -2.209e-13 | 2.572e-10 | 1 |
| primary | R-col-pca-full | 100 | 1 | 1 | -2.416e-13 | 2.556e-10 | 1 |
| primary | R-contrast | 100 | 1 | 0.93 | 0.0128002 | 2.210e-09 | 0.93 |
| primary | R-reg-mean | 100 | 0 | 0 | 2.19854 | 5.045e-05 | 0 |
| primary | R-reg-prof | 100 | 0 | 0 | 3.50774 | 1.744e-05 | 0 |
| thickness_adjusted | R-col-full | 100 | 1 | 0.97 | 0.000488749 | 1.939e-10 | 0.96 |
| thickness_adjusted | R-col-mean | 100 | 1 | 0.71 | 0.00782078 | 3.509e-09 | 0.7 |
| thickness_adjusted | R-col-pca-1 | 100 | 1 | 0.71 | 0.00790203 | 3.262e-10 | 0.7 |
| thickness_adjusted | R-col-pca-2 | 100 | 1 | 0.93 | 0.000628655 | 2.034e-10 | 0.91 |
| thickness_adjusted | R-col-pca-3 | 100 | 1 | 0.96 | 0.000572102 | 1.973e-10 | 0.96 |
| thickness_adjusted | R-col-pca-4 | 100 | 1 | 0.96 | 0.000517773 | 1.951e-10 | 0.96 |
| thickness_adjusted | R-col-pca-full | 100 | 1 | 0.97 | 0.000488749 | 1.939e-10 | 0.96 |
| thickness_adjusted | R-contrast | 100 | 1 | 0.88 | 0.020358 | 1.957e-09 | 0.88 |
| thickness_adjusted | R-reg-mean | 100 | 0 | 0 | 2.47444 | 4.267e-05 | 0 |
| thickness_adjusted | R-reg-prof | 100 | 0 | 0 | 3.963 | 1.637e-05 | 0 |

| analysis | representation | phase | n_fits | low_band_plateau_fraction | zero_matches_floor_fraction | rank_stability_fraction | max_relative_mse_range | max_band_prediction_difference_years | max_zero_floor_prediction_difference_years | minimum_rank | maximum_rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-col-full | inner_validation | 500 | 1 | 1 | 1 | 1.340e-08 | 2.555e-07 | 2.556e-10 | 120 | 122 |
| primary | R-col-full | outer_test | 100 | 1 | 1 | 1 | 7.815e-09 | 1.772e-07 | 1.776e-10 | 152 | 153 |
| primary | R-col-mean | inner_validation | 500 | 1 | 1 | 1 | 1.579e-07 | 3.938e-06 | 3.942e-09 | 120 | 122 |
| primary | R-col-mean | outer_test | 100 | 1 | 1 | 1 | 8.191e-08 | 3.571e-06 | 3.574e-09 | 152 | 153 |
| primary | R-col-pca-1 | inner_validation | 500 | 1 | 1 | 1 | 1.534e-08 | 3.771e-07 | 3.775e-10 | 120 | 122 |
| primary | R-col-pca-1 | outer_test | 100 | 1 | 1 | 1 | 7.558e-09 | 3.366e-07 | 3.370e-10 | 152 | 153 |
| primary | R-col-pca-2 | inner_validation | 500 | 1 | 1 | 1 | 1.400e-08 | 2.719e-07 | 2.724e-10 | 120 | 122 |
| primary | R-col-pca-2 | outer_test | 100 | 1 | 1 | 1 | 8.130e-09 | 1.952e-07 | 1.955e-10 | 152 | 153 |
| primary | R-col-pca-3 | inner_validation | 500 | 1 | 1 | 1 | 1.357e-08 | 2.588e-07 | 2.591e-10 | 120 | 122 |
| primary | R-col-pca-3 | outer_test | 100 | 1 | 1 | 1 | 7.900e-09 | 1.816e-07 | 1.821e-10 | 152 | 153 |
| primary | R-col-pca-4 | inner_validation | 500 | 1 | 1 | 1 | 1.345e-08 | 2.566e-07 | 2.572e-10 | 120 | 122 |
| primary | R-col-pca-4 | outer_test | 100 | 1 | 1 | 1 | 7.841e-09 | 1.786e-07 | 1.786e-10 | 152 | 153 |
| primary | R-col-pca-full | inner_validation | 500 | 1 | 1 | 1 | 1.340e-08 | 2.555e-07 | 2.556e-10 | 120 | 122 |
| primary | R-col-pca-full | outer_test | 100 | 1 | 1 | 1 | 7.815e-09 | 1.772e-07 | 1.776e-10 | 152 | 153 |
| primary | R-contrast | inner_validation | 500 | 1 | 1 | 1 | 1.059e-07 | 2.208e-06 | 2.210e-09 | 120 | 122 |
| primary | R-contrast | outer_test | 100 | 1 | 1 | 1 | 6.763e-08 | 1.625e-06 | 1.627e-09 | 152 | 153 |
| primary | R-reg-mean | inner_validation | 500 | 0 | 0.998 | 1 | 0.000969862 | 0.0471253 | 5.045e-05 | 68 | 68 |
| primary | R-reg-mean | outer_test | 100 | 0 | 1 | 1 | 0.000246661 | 0.00795148 | 1.998e-05 | 68 | 68 |
| primary | R-reg-prof | inner_validation | 500 | 0 | 1 | 1 | 0.000412851 | 0.0174181 | 1.744e-05 | 120 | 122 |
| primary | R-reg-prof | outer_test | 100 | 0 | 0.99 | 1 | 0.00106623 | 0.039134 | 3.921e-05 | 152 | 153 |
| thickness_adjusted | R-col-full | inner_validation | 500 | 1 | 1 | 1 | 9.134e-09 | 1.938e-07 | 1.939e-10 | 119 | 121 |
| thickness_adjusted | R-col-full | outer_test | 100 | 1 | 1 | 1 | 6.255e-09 | 1.599e-07 | 1.600e-10 | 151 | 152 |
| thickness_adjusted | R-col-mean | inner_validation | 500 | 1 | 1 | 1 | 9.633e-08 | 3.505e-06 | 3.509e-09 | 119 | 121 |
| thickness_adjusted | R-col-mean | outer_test | 100 | 1 | 1 | 1 | 7.248e-08 | 2.942e-06 | 2.945e-09 | 151 | 152 |
| thickness_adjusted | R-col-pca-1 | inner_validation | 500 | 1 | 1 | 1 | 9.070e-09 | 3.262e-07 | 3.262e-10 | 119 | 121 |
| thickness_adjusted | R-col-pca-1 | outer_test | 100 | 1 | 1 | 1 | 7.103e-09 | 2.691e-07 | 2.697e-10 | 151 | 152 |
| thickness_adjusted | R-col-pca-2 | inner_validation | 500 | 1 | 1 | 1 | 9.437e-09 | 2.033e-07 | 2.034e-10 | 119 | 121 |
| thickness_adjusted | R-col-pca-2 | outer_test | 100 | 1 | 1 | 1 | 6.571e-09 | 1.713e-07 | 1.713e-10 | 151 | 152 |
| thickness_adjusted | R-col-pca-3 | inner_validation | 500 | 1 | 1 | 1 | 9.219e-09 | 1.974e-07 | 1.973e-10 | 119 | 121 |
| thickness_adjusted | R-col-pca-3 | outer_test | 100 | 1 | 1 | 1 | 6.338e-09 | 1.628e-07 | 1.627e-10 | 151 | 152 |
| thickness_adjusted | R-col-pca-4 | inner_validation | 500 | 1 | 1 | 1 | 9.176e-09 | 1.950e-07 | 1.951e-10 | 119 | 121 |
| thickness_adjusted | R-col-pca-4 | outer_test | 100 | 1 | 1 | 1 | 6.282e-09 | 1.609e-07 | 1.615e-10 | 151 | 152 |
| thickness_adjusted | R-col-pca-full | inner_validation | 500 | 1 | 1 | 1 | 9.134e-09 | 1.938e-07 | 1.939e-10 | 119 | 121 |
| thickness_adjusted | R-col-pca-full | outer_test | 100 | 1 | 1 | 1 | 6.255e-09 | 1.599e-07 | 1.600e-10 | 151 | 152 |
| thickness_adjusted | R-contrast | inner_validation | 500 | 1 | 1 | 1 | 9.806e-08 | 1.956e-06 | 1.957e-09 | 119 | 121 |
| thickness_adjusted | R-contrast | outer_test | 100 | 1 | 1 | 1 | 5.842e-08 | 1.559e-06 | 1.560e-09 | 151 | 152 |
| thickness_adjusted | R-reg-mean | inner_validation | 500 | 0 | 1 | 1 | 0.000768434 | 0.037631 | 4.267e-05 | 68 | 68 |
| thickness_adjusted | R-reg-mean | outer_test | 100 | 0 | 1 | 1 | 0.000232759 | 0.00650342 | 1.611e-05 | 68 | 68 |
| thickness_adjusted | R-reg-prof | inner_validation | 500 | 0 | 1 | 1 | 0.000352658 | 0.0163506 | 1.637e-05 | 119 | 121 |
| thickness_adjusted | R-reg-prof | outer_test | 100 | 0 | 0.99 | 1 | 0.00101735 | 0.0316813 | 3.174e-05 | 151 | 152 |

平台标签要求低 α 区域 MSE 相对变化 ≤10⁻⁶，且相对 α=10⁻⁶ 的最大预测差 ≤0.001 年。α=0 与下界的接近也用相同数值诊断阈值。这些是重跑前固定的实用数值阈值，不是新的统计非劣效边界。完整连续差值均保留。

图 all_fold_low_alpha_curves.png 的线为每种协变量设定下 500 个内层拟合的中位数，阴影为最小至最大范围，不是 CI；各子图纵轴独立，MSE 相对变化以 ppm（10⁻⁶）为单位。alpha0 不放在对数坐标轴上，另在对照表报告。

## 3 样本外表现对照

| analysis | representation | selected_delta_r2 | alpha0_delta_r2 | delta_r2_difference | difference_ci_low | difference_ci_high | selected_mae | alpha0_mae | mae_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-col-full | 0.501181 | 0.501181 | 8.516e-13 | -6.078e-14 | 1.645e-12 | 5.62531 | 5.62531 | -6.332e-12 |
| primary | R-col-mean | 0.481242 | 0.481365 | 0.000122897 | -2.676e-06 | 0.000253107 | 5.76208 | 5.76131 | -0.000768129 |
| primary | R-col-pca-1 | 0.471566 | 0.471691 | 0.00012461 | -1.053e-05 | 0.000262615 | 5.82002 | 5.81943 | -0.000588339 |
| primary | R-col-pca-2 | 0.501195 | 0.501195 | 8.044e-13 | -1.803e-13 | 1.659e-12 | 5.62181 | 5.62181 | -5.792e-12 |
| primary | R-col-pca-3 | 0.501592 | 0.501592 | 8.387e-13 | -9.019e-14 | 1.648e-12 | 5.62208 | 5.62208 | -6.261e-12 |
| primary | R-col-pca-4 | 0.501243 | 0.501243 | 8.461e-13 | -7.155e-14 | 1.644e-12 | 5.62443 | 5.62443 | -6.350e-12 |
| primary | R-col-pca-full | 0.501181 | 0.501181 | 8.516e-13 | -6.078e-14 | 1.645e-12 | 5.62531 | 5.62531 | -6.332e-12 |
| primary | R-contrast | 0.474953 | 0.475825 | 0.000871941 | 0.000373388 | 0.00141809 | 5.86936 | 5.86565 | -0.00370388 |
| primary | R-reg-mean | 0.395599 | 0.0288669 | -0.366733 | -0.634303 | -0.170268 | 6.34226 | 7.86679 | 1.52453 |
| primary | R-reg-prof | 0.461281 | -0.861091 | -1.32237 | -1.76065 | -0.99466 | 5.94437 | 11.1159 | 5.17148 |
| thickness_adjusted | R-col-full | 0.244624 | 0.244656 | 3.177e-05 | -8.216e-06 | 7.166e-05 | 5.52197 | 5.52154 | -0.000429981 |
| thickness_adjusted | R-col-mean | 0.223669 | 0.224892 | 0.00122342 | -0.000122901 | 0.00259647 | 5.67952 | 5.67126 | -0.00826588 |
| thickness_adjusted | R-col-pca-1 | 0.216752 | 0.218068 | 0.00131559 | -0.000213355 | 0.00289663 | 5.71428 | 5.70564 | -0.00863678 |
| thickness_adjusted | R-col-pca-2 | 0.243137 | 0.243234 | 9.704e-05 | -1.191e-06 | 0.000199604 | 5.52736 | 5.52653 | -0.00082795 |
| thickness_adjusted | R-col-pca-3 | 0.244726 | 0.244772 | 4.593e-05 | 1.695e-06 | 9.044e-05 | 5.52063 | 5.52013 | -0.000503007 |
| thickness_adjusted | R-col-pca-4 | 0.244602 | 0.244648 | 4.623e-05 | 2.339e-06 | 9.046e-05 | 5.52164 | 5.52113 | -0.000508648 |
| thickness_adjusted | R-col-pca-full | 0.244624 | 0.244656 | 3.177e-05 | -8.216e-06 | 7.166e-05 | 5.52197 | 5.52154 | -0.000429981 |
| thickness_adjusted | R-contrast | 0.244853 | 0.246233 | 0.00138008 | 0.000702442 | 0.00210643 | 5.52997 | 5.52279 | -0.00718279 |
| thickness_adjusted | R-reg-mean | 0.163592 | -0.248179 | -0.411771 | -0.690484 | -0.214892 | 6.09359 | 7.83873 | 1.74514 |
| thickness_adjusted | R-reg-prof | 0.223608 | -1.12501 | -1.34862 | -1.77626 | -1.03303 | 5.74943 | 11.165 | 5.41554 |

selected 是原内层 29 点网格选出的 Ridge，floor 固定 α=10⁻⁶，alpha0 固定最小范数控制。ΔR² 差值为 alpha0−reference，正值有利于 alpha0；MAE 差值也是 alpha0−reference，负值有利于 alpha0。CI 为被试 bootstrap，重复 SD 单独保存在 oof_metrics_all_controls.csv，不是 CI。

全部三组指标及各自 CI、SD 见 oof_metrics_all_controls.csv；alpha0 对 selected 和 floor 的配对差值及 CI、最大预测差、预测差 RMSE 见 paired_alpha0_vs_reference.csv。极小数值差在 Markdown 四舍五入后可能显示为 0，应以 CSV 的完整精度为准。

## 4 判断与限制

- primary：100/100 个外层的内层汇总均满足低 α 平台的表征：['R-col-full', 'R-col-mean', 'R-col-pca-1', 'R-col-pca-2', 'R-col-pca-3', 'R-col-pca-4', 'R-col-pca-full', 'R-contrast']。
  α=0 内层 MSE 在全部外层均不超过原最优值的 1+10⁻⁶ 倍的表征：['R-col-full', 'R-col-pca-2', 'R-col-pca-3', 'R-col-pca-4', 'R-col-pca-full']。两条条件分别判断，不能混为一谈。
- thickness_adjusted：100/100 个外层的内层汇总均满足低 α 平台的表征：['R-col-full', 'R-col-mean', 'R-col-pca-1', 'R-col-pca-2', 'R-col-pca-3', 'R-col-pca-4', 'R-col-pca-full', 'R-contrast']。
  α=0 内层 MSE 在全部外层均不超过原最优值的 1+10⁻⁶ 倍的表征：[]。两条条件分别判断，不能混为一谈。

- 全部列表征、所有内外层及厚度设定中，alpha0 与固定下界的最大预测差为 3.942e-09 年。对原本选中下界的这些模型，下界已经近似零惩罚极限，没有必要仅为消除端点命中继续向下扩网格。
- 低 α 平台不等于整个网格的最优值必须为 0。对部分列均值、contrast 和厚度调整折，更大 α 的内层 MSE 仍更低；保留原嵌套选择，不按外层结果将所有模型替换为 alpha0。
- 主分析 R-reg-mean 固定 alpha0 相对原调参模型的 ΔR² 变化为 -0.366733，MAE 变化为 1.524532 年；区域表征的正则化不可因其他表征的平台结果而取消。
- 主分析 R-reg-prof 固定 alpha0 相对原调参模型的 ΔR² 变化为 -1.322372，MAE 变化为 5.171481 年；区域表征的正则化不可因其他表征的平台结果而取消。

- 全部拟合的伪逆秩在截断倍率 0.1–100 范围均稳定：True。独立直接 SVD 的预测误差与秩核对见 outputs/cohort_audit/alpha0_direct_svd_reference.json。
- 原 selected OOF 预测重现最大误差为 1.279e-13 年。
- 只有低 α 平台、alpha0 接近 floor、alpha0 内层表现与原最优值接近且秩稳定同时成立，才支持无需继续机械向下扩网格。仅有低 α 平台不足以把某个表征改成 alpha0。
- 数值平台不证明模型没有过拟合，也不证明表征间等效；近零高维模型对应标准化残差特征上的最小范数解。
- 这是按当前数据做的诊断性敏感性分析，没有新增显著性检验，也没有修改原 Holm38 族；没有实施 1-SE 规则。
- 继承原清洗/缺失结构、13 个深度、协变量和 PCA；bootstrap 条件于 OOF 拟合，没有每次重新训练。

## 5 输出

- config_plateau_alpha0.json、run_plateau_alpha0_array.sbatch：事先固定的数值阈值和计算配置。
- scripts/run_plateau_alpha0.py、test_plateau_alpha0.py、validate_plateau_alpha0.py、summarize_plateau_alpha0.py。
- outputs/ridge_plateau_alpha0/：每折诊断、低 α 曲线、固定 alpha0/floor/selected OOF、来源及输入 SHA256。
- outputs/summary_plateau_alpha0/：全部连续差值、平台比例、秩、bootstrap 指标、重复 SD、配对 CI 和图。
- reports/ridge_plateau_alpha0_report.md：本报告。
