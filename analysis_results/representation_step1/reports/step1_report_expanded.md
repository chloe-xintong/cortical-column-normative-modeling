# 扩展网格的 MD 年龄表征比较

**状态：候选，待确认。** 本次是在已见窄网格结果后固定的重跑修订，不能称为原始盲预注册。

## 1 做了什么
- 复用 Figure 5 CN196 的原有数据、20 次重复外层 5 折及内层 5 折；逐一核对拆分完全相同。
- α 双向扩展为 10⁻⁶ 至 10⁸，共 29 个值；内层仍按 MSE 选 α，保存完整曲线。
- 主指标恢复为年龄 OOF ΔR²；MAE 为辅助；同时列出区域均值与区域 21 深度 profile 两种基线。
- 主分析不含厚度；敏感性另加全局厚度。预处理、PCA 均只拟合训练折。
- 被试配对 bootstrap 10,000 次；固定 34 项 Holm 族包括厚度敏感性。

## 2 关键结果

| analysis | representation | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | delta_r2_repeat_sd | mae | mae_ci_low | mae_ci_high | mae_repeat_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-reg-mean | 0.41661 | 0.32225 | 0.51381 | 0.02068 | 6.20460 | 5.54329 | 6.90225 | 0.13774 |
| primary | R-reg-prof | 0.47987 | 0.37793 | 0.58208 | 0.02502 | 5.79984 | 5.17103 | 6.45604 | 0.11815 |
| primary | R-col-mean | 0.50561 | 0.42599 | 0.59276 | 0.01461 | 5.61200 | 4.98397 | 6.26078 | 0.08893 |
| primary | R-col-full | 0.51943 | 0.43151 | 0.61066 | 0.01419 | 5.54073 | 4.92596 | 6.17458 | 0.07612 |
| primary | R-col-pca-1 | 0.48480 | 0.40522 | 0.57112 | 0.01389 | 5.74384 | 5.10254 | 6.40400 | 0.07559 |
| primary | R-col-pca-2 | 0.51675 | 0.42633 | 0.60985 | 0.01451 | 5.53845 | 4.92646 | 6.17550 | 0.07514 |
| primary | R-col-pca-3 | 0.52010 | 0.43134 | 0.61200 | 0.01429 | 5.52996 | 4.91674 | 6.16487 | 0.07702 |
| primary | R-col-pca-4 | 0.51941 | 0.43085 | 0.61102 | 0.01421 | 5.53872 | 4.92440 | 6.17365 | 0.07610 |
| primary | R-col-pca-full | 0.51943 | 0.43151 | 0.61066 | 0.01419 | 5.54073 | 4.92596 | 6.17458 | 0.07612 |
| thickness_adjusted | R-reg-mean | 0.18965 | 0.11023 | 0.27021 | 0.01772 | 5.90017 | 5.26216 | 6.58455 | 0.16258 |
| thickness_adjusted | R-reg-prof | 0.25289 | 0.16050 | 0.34788 | 0.01964 | 5.55716 | 4.96985 | 6.18270 | 0.12836 |
| thickness_adjusted | R-col-mean | 0.24502 | 0.17492 | 0.32376 | 0.01581 | 5.58407 | 4.97749 | 6.21835 | 0.12376 |
| thickness_adjusted | R-col-full | 0.27104 | 0.19273 | 0.35759 | 0.01399 | 5.38575 | 4.78742 | 6.00605 | 0.09310 |
| thickness_adjusted | R-col-pca-1 | 0.22979 | 0.16364 | 0.30457 | 0.01492 | 5.66361 | 5.04017 | 6.31669 | 0.11862 |
| thickness_adjusted | R-col-pca-2 | 0.26293 | 0.18520 | 0.34914 | 0.01453 | 5.42607 | 4.81966 | 6.06005 | 0.09450 |
| thickness_adjusted | R-col-pca-3 | 0.27090 | 0.19200 | 0.35809 | 0.01423 | 5.38373 | 4.78357 | 6.00580 | 0.09374 |
| thickness_adjusted | R-col-pca-4 | 0.27071 | 0.19223 | 0.35757 | 0.01411 | 5.38689 | 4.78745 | 6.00833 | 0.09339 |
| thickness_adjusted | R-col-pca-full | 0.27104 | 0.19273 | 0.35759 | 0.01399 | 5.38575 | 4.78742 | 6.00605 | 0.09310 |

ΔR² = R²(协变量加表征) − R²(仅协变量)。CI 来自按被试 bootstrap；repeat_sd 仅是 20 次 CV 拆分变异，不是 CI。先平均每个被试的 OOF 损失，再计算指标；没有先平均预测。

区域均值为 68 个标量；区域 profile 为 68×21，保留深度信息。两种基线分别回答相对区域标量的信息增益、相对保留深度的区域表征的信息增益。旧 Fig 5 的 MAE 数值还受 log、协变量、α 和折设计差异影响，不能直接横比。

核对旧 Fig 5 保存的配对表：区域 profile − ico4 的 MAE 差 0.347735 年，95% CI [0.057035, 0.652521]，原始双侧 p=0.019798、BH-FDR q=0.052728。该表中的未显著指 FDR 校正后未达 0.05，原始 CI 未跨零。来源：`/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs/stability_lsqr/predefined_paired_bootstrap.csv`。

### 厚度调整引起的 PCA3 优势变化

| reference | metric | primary_advantage | adjusted_advantage | advantage_reduction | ci_low | ci_high | fraction_reduction_descriptive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-reg-mean | delta_r2_advantage | 0.10349 | 0.08125 | 0.02224 | -0.00497 | 0.05182 | 0.21490 |
| R-reg-mean | mae_advantage_years | 0.67463 | 0.51644 | 0.15819 | -0.03144 | 0.34694 | 0.23448 |
| R-reg-prof | delta_r2_advantage | 0.04023 | 0.01802 | 0.02222 | -0.00075 | 0.05085 | 0.55224 |
| R-reg-prof | mae_advantage_years | 0.26988 | 0.17343 | 0.09645 | -0.06946 | 0.25708 | 0.35737 |

- 相对 R-reg-mean，delta_r2_advantage 从 0.10349 缩小到 0.08125，点估计减少 21.5%；绝对减少的 95% CI [-0.00497, 0.05182]。
- 相对 R-reg-mean，mae_advantage_years 从 0.67463 缩小到 0.51644，点估计减少 23.4%；绝对减少的 95% CI [-0.03144, 0.34694]。
- 相对 R-reg-prof，delta_r2_advantage 从 0.04023 缩小到 0.01802，点估计减少 55.2%；绝对减少的 95% CI [-0.00075, 0.05085]。
- 相对 R-reg-prof，mae_advantage_years 从 0.26988 缩小到 0.17343，点估计减少 35.7%；绝对减少的 95% CI [-0.06946, 0.25708]。

优势减少为未调整优势减去调整后优势，正值表示缩小。ΔR² 优势采用同一分析内相对区域表征的差值，避免把协变量基线改善全部解释成 MD 与厚度重叠。比例仅描述点估计；CI 对优势的绝对变化做配对重抽样。部分信息重叠是相容解释，不是因果或中介比例结论。

## 3 按判断标准得出的结论

- primary：合格表征中最高 ΔR² 为 R-col-pca-3，0.52010，95% CI [0.43134, 0.61200]。这是当前网格排序，不宣布最终选择。
  PCA-3 相对 R-reg-mean 的 ΔR² 差值 0.10349，95% CI [0.03740, 0.17291]；Holm34 p=0.04800，优越性判据：True。
  PCA-3 相对 R-reg-prof 的 ΔR² 差值 0.04023，95% CI [-0.00895, 0.10335]；Holm34 p=1.00000，优越性判据：False。
  PCA-3 相对全列的 ΔR² 差值 0.00067，95% CI [-0.00074, 0.00202]；Holm34 p=0.00340，−0.01 非劣效判据：True。该证据支持简约性讨论，不证明性能更优。
- thickness_adjusted：合格表征中最高 ΔR² 为 R-col-full，0.27104，95% CI [0.19273, 0.35759]。这是当前网格排序，不宣布最终选择。
  PCA-3 相对 R-reg-mean 的 ΔR² 差值 0.08125，95% CI [0.02537, 0.13969]；Holm34 p=0.07539，优越性判据：False。
  PCA-3 相对 R-reg-prof 的 ΔR² 差值 0.01802，95% CI [-0.02462, 0.06995]；Holm34 p=1.00000，优越性判据：False。
  PCA-3 相对全列的 ΔR² 差值 -0.00013，95% CI [-0.00124, 0.00095]；Holm34 p=0.00340，−0.01 非劣效判据：True。该证据支持简约性讨论，不证明性能更优。

完整比较如下。所有效应均是 ΔR²(X) − ΔR²(reference)，正值有利于 X；非劣效只与 −0.01 比较，没有 MAE 非劣效边界。CI 为 pointwise 95% bootstrap 区间，p_holm_34 控制整个 34 项比较族。criterion_passed 要求方差门槛、CI 下限越过相应边界及 Holm p<0.05。

| analysis | representation | reference | test | margin | delta_r2_difference | ci_low | ci_high | eligible | p_bootstrap | p_holm_input | p_holm_34 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-reg-prof | R-reg-mean | superiority | 0.00000 | 0.06326 | 0.01045 | 0.11264 | True | 0.00580 | 0.00580 | 0.12759 | False |
| primary | R-col-mean | R-reg-mean | superiority | 0.00000 | 0.08899 | 0.04056 | 0.14780 | True | 0.00180 | 0.00180 | 0.05039 | False |
| primary | R-col-full | R-reg-mean | superiority | 0.00000 | 0.10282 | 0.03750 | 0.17155 | True | 0.00170 | 0.00170 | 0.04930 | True |
| primary | R-col-pca-1 | R-reg-mean | superiority | 0.00000 | 0.06819 | 0.01615 | 0.13093 | False | 0.01760 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-2 | R-reg-mean | superiority | 0.00000 | 0.10013 | 0.03337 | 0.17102 | False | 0.00260 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-3 | R-reg-mean | superiority | 0.00000 | 0.10349 | 0.03740 | 0.17291 | True | 0.00160 | 0.00160 | 0.04800 | True |
| primary | R-col-pca-4 | R-reg-mean | superiority | 0.00000 | 0.10280 | 0.03687 | 0.17192 | True | 0.00190 | 0.00190 | 0.05129 | False |
| primary | R-col-mean | R-reg-prof | superiority | 0.00000 | 0.02574 | -0.03279 | 0.09760 | True | 0.21348 | 0.21348 | 1.00000 | False |
| primary | R-col-full | R-reg-prof | superiority | 0.00000 | 0.03956 | -0.00918 | 0.10230 | True | 0.09559 | 0.09559 | 1.00000 | False |
| primary | R-col-pca-1 | R-reg-prof | superiority | 0.00000 | 0.00494 | -0.06064 | 0.08296 | False | 0.42876 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-2 | R-reg-prof | superiority | 0.00000 | 0.03688 | -0.01416 | 0.10174 | False | 0.11539 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | 0.04023 | -0.00895 | 0.10335 | True | 0.09329 | 0.09329 | 1.00000 | False |
| primary | R-col-pca-4 | R-reg-prof | superiority | 0.00000 | 0.03954 | -0.00942 | 0.10248 | True | 0.09599 | 0.09599 | 1.00000 | False |
| primary | R-col-pca-1 | R-col-full | noninferiority | -0.01000 | -0.03462 | -0.07309 | 0.00973 | False | 0.88261 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-2 | R-col-full | noninferiority | -0.01000 | -0.00268 | -0.00982 | 0.00447 | False | 0.02320 | 1.00000 | 1.00000 | False |
| primary | R-col-pca-3 | R-col-full | noninferiority | -0.01000 | 0.00067 | -0.00074 | 0.00202 | True | 0.00010 | 0.00010 | 0.00340 | True |
| primary | R-col-pca-4 | R-col-full | noninferiority | -0.01000 | -0.00002 | -0.00074 | 0.00061 | True | 0.00010 | 0.00010 | 0.00340 | True |
| thickness_adjusted | R-reg-prof | R-reg-mean | superiority | 0.00000 | 0.06324 | 0.01552 | 0.10906 | True | 0.00350 | 0.00350 | 0.08049 | False |
| thickness_adjusted | R-col-mean | R-reg-mean | superiority | 0.00000 | 0.05537 | 0.01527 | 0.10314 | True | 0.01260 | 0.01260 | 0.26457 | False |
| thickness_adjusted | R-col-full | R-reg-mean | superiority | 0.00000 | 0.08138 | 0.02606 | 0.13959 | True | 0.00290 | 0.00290 | 0.07539 | False |
| thickness_adjusted | R-col-pca-1 | R-reg-mean | superiority | 0.00000 | 0.04014 | -0.00429 | 0.09126 | False | 0.05989 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-2 | R-reg-mean | superiority | 0.00000 | 0.07327 | 0.01701 | 0.13152 | False | 0.00720 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-mean | superiority | 0.00000 | 0.08125 | 0.02537 | 0.13969 | True | 0.00310 | 0.00310 | 0.07539 | False |
| thickness_adjusted | R-col-pca-4 | R-reg-mean | superiority | 0.00000 | 0.08106 | 0.02548 | 0.13937 | True | 0.00300 | 0.00300 | 0.07539 | False |
| thickness_adjusted | R-col-mean | R-reg-prof | superiority | 0.00000 | -0.00787 | -0.05733 | 0.04784 | True | 0.61744 | 0.61744 | 1.00000 | False |
| thickness_adjusted | R-col-full | R-reg-prof | superiority | 0.00000 | 0.01815 | -0.02410 | 0.06955 | True | 0.22698 | 0.22698 | 1.00000 | False |
| thickness_adjusted | R-col-pca-1 | R-reg-prof | superiority | 0.00000 | -0.02310 | -0.07895 | 0.03893 | False | 0.78602 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-2 | R-reg-prof | superiority | 0.00000 | 0.01004 | -0.03542 | 0.06411 | False | 0.33817 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | 0.01802 | -0.02462 | 0.06995 | True | 0.23078 | 0.23078 | 1.00000 | False |
| thickness_adjusted | R-col-pca-4 | R-reg-prof | superiority | 0.00000 | 0.01782 | -0.02471 | 0.06952 | True | 0.23178 | 0.23178 | 1.00000 | False |
| thickness_adjusted | R-col-pca-1 | R-col-full | noninferiority | -0.01000 | -0.04125 | -0.07304 | -0.00603 | False | 0.97290 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-2 | R-col-full | noninferiority | -0.01000 | -0.00811 | -0.01520 | -0.00136 | False | 0.29427 | 1.00000 | 1.00000 | False |
| thickness_adjusted | R-col-pca-3 | R-col-full | noninferiority | -0.01000 | -0.00013 | -0.00124 | 0.00095 | True | 0.00010 | 0.00010 | 0.00340 | True |
| thickness_adjusted | R-col-pca-4 | R-col-full | noninferiority | -0.01000 | -0.00033 | -0.00091 | 0.00019 | True | 0.00010 | 0.00010 | 0.00340 | True |

## 4 异常或需要决定的问题

| analysis | representation | alpha_lower_fraction | alpha_upper_fraction | variance_gate_all_folds |
| --- | --- | --- | --- | --- |
| primary | R-reg-mean | 0.00000 | 0.00000 | True |
| primary | R-reg-prof | 0.00000 | 0.00000 | True |
| primary | R-col-mean | 0.74000 | 0.00000 | True |
| primary | R-col-full | 0.97000 | 0.00000 | True |
| primary | R-col-pca-1 | 0.75000 | 0.00000 | False |
| primary | R-col-pca-2 | 0.89000 | 0.00000 | False |
| primary | R-col-pca-3 | 0.95000 | 0.00000 | True |
| primary | R-col-pca-4 | 0.97000 | 0.00000 | True |
| primary | R-col-pca-full | 0.97000 | 0.00000 | True |
| thickness_adjusted | R-reg-mean | 0.00000 | 0.00000 | True |
| thickness_adjusted | R-reg-prof | 0.00000 | 0.00000 | True |
| thickness_adjusted | R-col-mean | 0.48000 | 0.00000 | True |
| thickness_adjusted | R-col-full | 0.92000 | 0.00000 | True |
| thickness_adjusted | R-col-pca-1 | 0.52000 | 0.00000 | False |
| thickness_adjusted | R-col-pca-2 | 0.77000 | 0.00000 | False |
| thickness_adjusted | R-col-pca-3 | 0.82000 | 0.00000 | True |
| thickness_adjusted | R-col-pca-4 | 0.91000 | 0.00000 | True |
| thickness_adjusted | R-col-pca-full | 0.92000 | 0.00000 | True |

- 下界是 10⁻⁶，上界是 10⁸；分方向给出命中率。命中上界表示更强正则化尚未充分探索，不能判断已经过度收缩；命中下界表示更小惩罚尚未充分探索。仍有边界问题时保留候选状态，不自动反复扩网格。
- 区域 profile 扩网格后内层最小 MSE 不增加，但主分析 OOF ΔR² 从 0.48943 变为 0.47987，MAE 从 5.73984 变为 5.79984 年。调参目标改善不保证外层泛化改善；未宣称这些新旧差异显著。
- 固定 Holm 族为 2×(7 个区域均值对照 + 6 个区域 profile 对照 + 4 个非劣效)=34，包含厚度分析；未通过全部内外训练折 95% 方差门槛的 PCA 的校正输入 p=1，不缩小族。全 21 PC 只作恒等性控制。
- 主分析 PCA-3 相对区域均值的 Holm p 约 0.048，接近 0.05；固定 10,000 次 bootstrap 的 Monte Carlo 误差会影响临界判断，不据此宣布最终选择，也不根据该值追加到显著为止。厚度调整后此比较未通过 Holm。
- 即使通过全列非劣效，PCA-3 也只支持在容许损失下考虑更简约的表征；不能称为性能优于全列。CI 包含 0 不证明等效。
- 若后续正式采用 PCA-3，必须单独完成 PC 得分上的规范模型校准；本次不启动该步骤。
- Bootstrap CI 条件于当前 OOF 拟合，没有在每次 bootstrap 中重新训练。PLS/弹性网络与原始尺度 MD 敏感性仍未运行。
- 全 196 人、P3/P4 并入 P1 的规则不变；保留 D0271/D0285，遵守固定队列决定。

## 5 新增或修改的文件

- reports/review_and_rerun_record.md：问题记录、旧结果、重跑前固定的方案。
- config_expanded.json、run_expanded_array.sbatch：固定网格和比较族、计算提交。
- scripts/run_analysis.py、validate_outputs.py：可配置网格、内层 MSE 曲线、拆分与来源核对。
- scripts/summarize_expanded.py：ΔR² 主要推断、双基线、Holm34、厚度优势变化、旧网格对照。
- outputs/ridge_expanded/、outputs/summary_expanded/：独立的完整结果与元数据。
- archive/narrow_grid_source/：原代码、配置和报告；旧数值输出保留在原目录。
