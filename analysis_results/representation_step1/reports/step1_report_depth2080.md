# 深度 20 至 80 百分比的 MD 年龄表征比较

**状态：候选，待确认。** 本次在已见历史结果后，按用户新增深度限制和 contrast 定义重算全部表征；38 项比较族在重跑前固定。历史 21 深度结果保留。

## 1 做了什么
- Figure 5 固定 CN196，原有 20 次重复外层 5 折与内层 5 折；逐一核对所有拆分未变。
- 所有区域和列表征仅用原索引 4–16，即 pial→white 方向的 20–80%，共 13 个深度。
- 新增每个 ico4 节点一个 R-contrast，共 4,687 维；外块原索引 4–7，内块原索引 13–16。
- log → 表征构建 → 训练折填补、协变量残差化、标准化 → 折内 PCA；PC 不再逐成分标准化。
- α 为 10⁻⁶–10⁸ 的 29 个值；主指标 ΔR²，辅助 MAE；同时运行全局厚度协变量敏感性。

## 2 关键结果

| representation | features | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | delta_r2_repeat_sd | mae | mae_ci_low | mae_ci_high | mae_repeat_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-reg-mean | 68 | 0.39560 | 0.30269 | 0.49140 | 0.02208 | 6.34226 | 5.67796 | 7.04276 | 0.12661 |
| R-reg-prof | 884 | 0.46128 | 0.36489 | 0.55878 | 0.02320 | 5.94437 | 5.31183 | 6.60794 | 0.12689 |
| R-col-mean | 4687 | 0.48124 | 0.40524 | 0.56543 | 0.01388 | 5.76208 | 5.12197 | 6.42791 | 0.07924 |
| R-col-full | 60931 | 0.50118 | 0.42225 | 0.58617 | 0.01330 | 5.62531 | 4.99365 | 6.28057 | 0.06297 |
| R-col-pca-1 | 4687 | 0.47157 | 0.39485 | 0.55605 | 0.01387 | 5.82002 | 5.16857 | 6.49103 | 0.07517 |
| R-col-pca-2 | 9374 | 0.50119 | 0.42131 | 0.58627 | 0.01346 | 5.62181 | 4.99170 | 6.27677 | 0.06223 |
| R-col-pca-3 | 14061 | 0.50159 | 0.42240 | 0.58672 | 0.01336 | 5.62208 | 4.99155 | 6.27674 | 0.06274 |
| R-col-pca-4 | 18748 | 0.50124 | 0.42218 | 0.58631 | 0.01333 | 5.62443 | 4.99305 | 6.27942 | 0.06292 |
| R-col-pca-full | 60931 | 0.50118 | 0.42225 | 0.58617 | 0.01330 | 5.62531 | 4.99365 | 6.28057 | 0.06297 |
| R-contrast | 4687 | 0.47495 | 0.35405 | 0.58255 | 0.02028 | 5.86936 | 5.24263 | 6.53773 | 0.07934 |

### 厚度调整结果

| representation | features | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | delta_r2_repeat_sd | mae | mae_ci_low | mae_ci_high | mae_repeat_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-reg-mean | 68 | 0.16359 | 0.08685 | 0.24048 | 0.02081 | 6.09359 | 5.44765 | 6.78763 | 0.15995 |
| R-reg-prof | 884 | 0.22361 | 0.14009 | 0.31109 | 0.02234 | 5.74943 | 5.14077 | 6.39144 | 0.15123 |
| R-col-mean | 4687 | 0.22367 | 0.16026 | 0.29594 | 0.01478 | 5.67952 | 5.05246 | 6.33889 | 0.11906 |
| R-col-full | 60931 | 0.24462 | 0.17774 | 0.32209 | 0.01335 | 5.52197 | 4.90460 | 6.17111 | 0.08950 |
| R-col-pca-1 | 4687 | 0.21675 | 0.15401 | 0.28852 | 0.01431 | 5.71428 | 5.07755 | 6.37579 | 0.11460 |
| R-col-pca-2 | 9374 | 0.24314 | 0.17636 | 0.32072 | 0.01371 | 5.52736 | 4.90948 | 6.17927 | 0.09031 |
| R-col-pca-3 | 14061 | 0.24473 | 0.17775 | 0.32233 | 0.01342 | 5.52063 | 4.90366 | 6.17032 | 0.08960 |
| R-col-pca-4 | 18748 | 0.24460 | 0.17772 | 0.32213 | 0.01337 | 5.52164 | 4.90443 | 6.17095 | 0.08952 |
| R-col-pca-full | 60931 | 0.24462 | 0.17774 | 0.32209 | 0.01335 | 5.52197 | 4.90460 | 6.17111 | 0.08950 |
| R-contrast | 4687 | 0.24485 | 0.15106 | 0.33850 | 0.01579 | 5.52997 | 4.91346 | 6.18573 | 0.07708 |

ΔR² = R²(协变量加表征) − R²(仅协变量)。CI 为按被试配对 bootstrap 10,000 次所得 pointwise 95% CI；repeat_sd 是 20 次交叉验证拆分的波动，不是 CI。每个被试先平均 20 次 OOF 损失，再计算指标，未先平均预测。

区域均值为 68 维；区域 profile 为 68×13=884 维；列均值为 4,687 维；完整列为 4,687×13=60,931 维。PCA k=1–4，全成分控制 k=13。全局厚度在主分析中既不是协变量也不是特征。

R-contrast = mean(log MD[4,5,6,7]) − mean(log MD[13,14,15,16])。它是平均对数之差，不是先求原始 MD 块均值再取 log，也不是先标准化各深度再作差。两个块各需 4 个深度完整，否则特征记缺失、再按训练折填补；两块不重叠。正值表示 pial 侧块 log MD 更高。

### 厚度调整引起的优势变化

| representation | reference | metric | primary_advantage | adjusted_advantage | advantage_reduction | ci_low | ci_high | fraction_reduction_descriptive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-col-pca-3 | R-reg-mean | delta_r2_advantage | 0.10599 | 0.08113 | 0.02486 | -0.00345 | 0.05669 | 0.23453 |
| R-col-pca-3 | R-reg-mean | mae_advantage_years | 0.72018 | 0.57295 | 0.14723 | -0.05324 | 0.34014 | 0.20443 |
| R-col-pca-3 | R-reg-prof | delta_r2_advantage | 0.04031 | 0.02112 | 0.01919 | -0.00966 | 0.05396 | 0.47612 |
| R-col-pca-3 | R-reg-prof | mae_advantage_years | 0.32229 | 0.22880 | 0.09349 | -0.12067 | 0.30482 | 0.29008 |
| R-contrast | R-reg-mean | delta_r2_advantage | 0.07935 | 0.08126 | -0.00191 | -0.04457 | 0.04020 | -0.02403 |
| R-contrast | R-reg-mean | mae_advantage_years | 0.47290 | 0.56362 | -0.09071 | -0.35154 | 0.15926 | -0.19183 |
| R-contrast | R-reg-prof | delta_r2_advantage | 0.01367 | 0.02124 | -0.00757 | -0.04279 | 0.02967 | -0.55388 |
| R-contrast | R-reg-prof | mae_advantage_years | 0.07501 | 0.21946 | -0.14445 | -0.34250 | 0.04262 | -1.92568 |

分别量化 PCA-3 与 R-contrast 相对两种区域基线的优势。优势减少为未调整减去调整后，正值表示缩小；比例仅描述点估计，不作因果或中介比例解释，须同时查看减少量 CI。

## 3 按判断标准得出的结论

- primary：合格表征中最高 ΔR² 为 R-col-pca-3，0.50159，MAE=5.622 年。排序为描述性结果，表征仍标记候选。
  R-contrast 相对 R-reg-mean：ΔR² 差值 0.07935，95% CI [-0.03325, 0.18043]，Holm38 p=1.00000；优越性判据通过：False。
  R-contrast 相对 R-reg-prof：ΔR² 差值 0.01367，95% CI [-0.06758, 0.09457]，Holm38 p=1.00000；优越性判据通过：False。
  R-col-pca-2 相对 R-reg-mean：ΔR² 差值 0.10560，95% CI [0.04625, 0.17424]，Holm38 p=0.06719；优越性判据通过：False。
  R-col-pca-2 相对 R-reg-prof：ΔR² 差值 0.03991，95% CI [-0.01139, 0.10603]，Holm38 p=1.00000；优越性判据通过：False。
  R-col-pca-3 相对 R-reg-mean：ΔR² 差值 0.10599，95% CI [0.04730, 0.17449]，Holm38 p=0.06599；优越性判据通过：False。
  R-col-pca-3 相对 R-reg-prof：ΔR² 差值 0.04031，95% CI [-0.01066, 0.10618]，Holm38 p=1.00000；优越性判据通过：False。
- thickness_adjusted：合格表征中最高 ΔR² 为 R-contrast，0.24485，MAE=5.530 年。排序为描述性结果，表征仍标记候选。
  R-contrast 相对 R-reg-mean：ΔR² 差值 0.08126，95% CI [-0.00385, 0.16070]，Holm38 p=0.45995；优越性判据通过：False。
  R-contrast 相对 R-reg-prof：ΔR² 差值 0.02124，95% CI [-0.03793, 0.07947]，Holm38 p=1.00000；优越性判据通过：False。
  R-col-pca-2 相对 R-reg-mean：ΔR² 差值 0.07954，95% CI [0.02770, 0.13946]，Holm38 p=0.11039；优越性判据通过：False。
  R-col-pca-2 相对 R-reg-prof：ΔR² 差值 0.01953，95% CI [-0.02565, 0.07125]，Holm38 p=1.00000；优越性判据通过：False。
  R-col-pca-3 相对 R-reg-mean：ΔR² 差值 0.08113，95% CI [0.02957, 0.14070]，Holm38 p=0.10139；优越性判据通过：False。
  R-col-pca-3 相对 R-reg-prof：ΔR² 差值 0.02112，95% CI [-0.02334, 0.07243]，Holm38 p=1.00000；优越性判据通过：False。

| analysis | representation | reference | test | margin | delta_r2_difference | ci_low | ci_high | eligible | p_bootstrap | p_holm_input | p_holm_38 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-col-pca-2 | R-reg-mean | superiority | 0.00000 | 0.10560 | 0.04625 | 0.17424 | True | 0.00240 | 0.00240 | 0.06719 | False |
| primary | R-col-pca-3 | R-reg-mean | superiority | 0.00000 | 0.10599 | 0.04730 | 0.17449 | True | 0.00220 | 0.00220 | 0.06599 | False |
| primary | R-contrast | R-reg-mean | superiority | 0.00000 | 0.07935 | -0.03325 | 0.18043 | True | 0.06819 | 0.06819 | 1.00000 | False |
| primary | R-col-pca-2 | R-reg-prof | superiority | 0.00000 | 0.03991 | -0.01139 | 0.10603 | True | 0.09449 | 0.09449 | 1.00000 | False |
| primary | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | 0.04031 | -0.01066 | 0.10618 | True | 0.09249 | 0.09249 | 1.00000 | False |
| primary | R-contrast | R-reg-prof | superiority | 0.00000 | 0.01367 | -0.06758 | 0.09457 | True | 0.37866 | 0.37866 | 1.00000 | False |
| primary | R-col-pca-2 | R-col-full | noninferiority | -0.01000 | 0.00001 | -0.00222 | 0.00213 | True | 0.00010 | 0.00010 | 0.00380 | True |
| primary | R-col-pca-3 | R-col-full | noninferiority | -0.01000 | 0.00041 | 0.00008 | 0.00073 | True | 0.00010 | 0.00010 | 0.00380 | True |
| thickness_adjusted | R-col-pca-2 | R-reg-mean | superiority | 0.00000 | 0.07954 | 0.02770 | 0.13946 | True | 0.00480 | 0.00480 | 0.11039 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-mean | superiority | 0.00000 | 0.08113 | 0.02957 | 0.14070 | True | 0.00390 | 0.00390 | 0.10139 | False |
| thickness_adjusted | R-contrast | R-reg-mean | superiority | 0.00000 | 0.08126 | -0.00385 | 0.16070 | True | 0.02300 | 0.02300 | 0.45995 | False |
| thickness_adjusted | R-col-pca-2 | R-reg-prof | superiority | 0.00000 | 0.01953 | -0.02565 | 0.07125 | True | 0.22108 | 0.22108 | 1.00000 | False |
| thickness_adjusted | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | 0.02112 | -0.02334 | 0.07243 | True | 0.20018 | 0.20018 | 1.00000 | False |
| thickness_adjusted | R-contrast | R-reg-prof | superiority | 0.00000 | 0.02124 | -0.03793 | 0.07947 | True | 0.25197 | 0.25197 | 1.00000 | False |
| thickness_adjusted | R-col-pca-2 | R-col-full | noninferiority | -0.01000 | -0.00149 | -0.00363 | 0.00046 | True | 0.00010 | 0.00010 | 0.00380 | True |
| thickness_adjusted | R-col-pca-3 | R-col-full | noninferiority | -0.01000 | 0.00010 | -0.00020 | 0.00039 | True | 0.00010 | 0.00010 | 0.00380 | True |

完整 38 项比较保存在 primary_delta_r2_comparisons.csv。固定比较族包含主分析和厚度敏感性：每个分析相对区域均值 8 项、相对区域 profile 7 项、PCA-1–4 相对全列非劣效 4 项，合计 2×(8+7+4)=38。contrast 不新增非劣效检验。未通过全部内外训练折 95% 方差门槛的 PCA 只描述，Holm 输入 p=1，不缩小比较族。

所有检验均按 ΔR² 差值，正值有利于被比较表征；非劣效界为 −0.01，不套用于 MAE。非劣效只支持容许损失下的简约性讨论，不证明优越；CI 跨 0 不证明等效。正式判据同时要求 gate、CI 下限超过边界和 Holm p<0.05。

## 4 异常或需要决定的问题

| analysis | representation | alpha_lower_fraction | alpha_upper_fraction | variance_gate_all_folds |
| --- | --- | --- | --- | --- |
| primary | R-reg-mean | 0.00000 | 0.00000 | True |
| primary | R-reg-prof | 0.00000 | 0.00000 | True |
| primary | R-col-mean | 0.94000 | 0.00000 | True |
| primary | R-col-full | 1.00000 | 0.00000 | True |
| primary | R-col-pca-1 | 0.93000 | 0.00000 | False |
| primary | R-col-pca-2 | 1.00000 | 0.00000 | True |
| primary | R-col-pca-3 | 1.00000 | 0.00000 | True |
| primary | R-col-pca-4 | 1.00000 | 0.00000 | True |
| primary | R-col-pca-full | 1.00000 | 0.00000 | True |
| primary | R-contrast | 0.93000 | 0.00000 | True |
| thickness_adjusted | R-reg-mean | 0.00000 | 0.00000 | True |
| thickness_adjusted | R-reg-prof | 0.00000 | 0.00000 | True |
| thickness_adjusted | R-col-mean | 0.70000 | 0.00000 | True |
| thickness_adjusted | R-col-full | 0.96000 | 0.00000 | True |
| thickness_adjusted | R-col-pca-1 | 0.70000 | 0.00000 | False |
| thickness_adjusted | R-col-pca-2 | 0.91000 | 0.00000 | True |
| thickness_adjusted | R-col-pca-3 | 0.96000 | 0.00000 | True |
| thickness_adjusted | R-col-pca-4 | 0.96000 | 0.00000 | True |
| thickness_adjusted | R-col-pca-full | 0.96000 | 0.00000 | True |
| thickness_adjusted | R-contrast | 0.88000 | 0.00000 | True |

- α 下界为 10⁻⁶、上界为 10⁸，端点按方向分别报告，不自动看到结果后反复扩网格。
- 全 13 PC 的显式正交投影须与 13 深度完整列预测误差 <1e-10；正式模型复用等价核。
- 原始 0–100% 的数据文件只作只读来源；所有模型、PCA、均值和 contrast 均从选定的 13 深度构建，不使用两端深度。
- 输入沿用既有 21 深度清洗及缺失结构；没有按 13 深度重新判断 column_valid 或恢复先前整列剔除的节点。本次是固定清洗规则下的深度与表征比较，缺失结构仍可能反映原清洗规则。
- 历史 21 深度结果不混入当前 Holm 比较族。新旧深度范围指标对照仅描述，保存于 descriptive_depth_range_comparison.csv；未据此作额外显著性声明。
- 95% 方差门槛是在本次 13 深度标准化残差上重新计算，旧 21 深度下的合格 k 不直接继承。
- Bootstrap CI 条件于 OOF 拟合；没有每次重训。若后续正式选择 PC 表征，另需完成 PC 得分规范模型校准。PLS/弹性网络及原始尺度 MD 敏感性尚未运行。

## 5 新增或修改的文件

- config_depth2080.json、run_depth2080_array.sbatch：深度、contrast、38 项比较族和运行配置。
- scripts/run_depth2080.py、test_depth2080.py、validate_depth2080.py：模型、端点/符号/log 顺序/无泄露测试和实际数据检查。
- scripts/summarize_depth2080.py、report_depth2080.py：指标、双基线推断、厚度变化、报告与图。
- outputs/ridge_depth2080/、outputs/summary_depth2080/：独立的 OOF、内层曲线、PCA 方差、拆分及元数据。
- reports/step1_report_depth2080.md：本报告。
