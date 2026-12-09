# 原始 MD 表征的 GCC 样本外预测

**探索性认知分析。** 根据用户请求，把结局改为 GCC；不使用年龄模型的预测或已选 α 代替认知模型。全部结论限于这 196 名 CN、当前模型和重采样方案。

## 1 做了什么
- 使用固定 Figure 5 CN196；196 人 GCC 均完整，按原扫描匹配临床访视一对一合并，不填补认知结局。
- 10 个表征：contrast 用 20–80% 的两个块，其他全部用 0–100% 的 21 深度。
- 主分析协变量为年龄、性别、协议、覆盖率和全局厚度；去厚度敏感性保留其余协变量。厚度不是惩罚特征。
- 沿用 20 次重复、外层 5 折和内层 5 折的受试者拆分；每个训练折重估填补、残差化、标准化、PCA 和 α。
- 主指标 ΔR²，按被试 bootstrap 10,000 次；PCA-3 对区域 profile 的单侧配对检验及固定 Holm38 同时报告。

## 2 关键结果

### 主分析 调整年龄和厚度

| representation | features | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | delta_r2_repeat_sd | r2 | mae | mae_ci_low | mae_ci_high | mae_repeat_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-reg-mean | 68 | -0.00732 | -0.01168 | -0.00279 | 0.00745 | 0.09884 | 0.41157 | 0.36561 | 0.46127 | 0.00484 |
| R-reg-prof | 1428 | -0.00575 | -0.00885 | -0.00271 | 0.00734 | 0.10042 | 0.41119 | 0.36525 | 0.46100 | 0.00576 |
| R-col-mean | 4687 | -0.01447 | -0.02971 | -0.00408 | 0.01754 | 0.09169 | 0.41446 | 0.36854 | 0.46394 | 0.00477 |
| R-col-full | 98427 | -0.01423 | -0.02854 | -0.00417 | 0.01073 | 0.09193 | 0.41430 | 0.36849 | 0.46373 | 0.00498 |
| R-col-pca-1 | 4687 | -0.01769 | -0.03618 | -0.00468 | 0.01749 | 0.08847 | 0.41512 | 0.36917 | 0.46435 | 0.00468 |
| R-col-pca-2 | 9374 | -0.01481 | -0.03000 | -0.00424 | 0.01231 | 0.09135 | 0.41441 | 0.36872 | 0.46384 | 0.00506 |
| R-col-pca-3 | 14061 | -0.01469 | -0.02976 | -0.00412 | 0.01129 | 0.09147 | 0.41449 | 0.36870 | 0.46381 | 0.00502 |
| R-col-pca-4 | 18748 | -0.01439 | -0.02887 | -0.00422 | 0.01088 | 0.09177 | 0.41435 | 0.36854 | 0.46380 | 0.00500 |
| R-col-pca-full | 98427 | -0.01423 | -0.02854 | -0.00417 | 0.01073 | 0.09193 | 0.41430 | 0.36849 | 0.46373 | 0.00498 |
| R-contrast | 4687 | -0.01831 | -0.03013 | -0.00774 | 0.01640 | 0.08785 | 0.41483 | 0.36874 | 0.46471 | 0.00633 |

### 去厚度敏感性 仍调整年龄

| representation | features | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | delta_r2_repeat_sd | r2 | mae | mae_ci_low | mae_ci_high | mae_repeat_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-reg-mean | 68 | -0.00720 | -0.01141 | -0.00280 | 0.00744 | 0.10806 | 0.40956 | 0.36395 | 0.45921 | 0.00473 |
| R-reg-prof | 1428 | -0.00544 | -0.00854 | -0.00261 | 0.00760 | 0.10982 | 0.40917 | 0.36370 | 0.45875 | 0.00469 |
| R-col-mean | 4687 | -0.01197 | -0.02286 | -0.00432 | 0.01684 | 0.10329 | 0.41175 | 0.36631 | 0.46117 | 0.00429 |
| R-col-full | 98427 | -0.01285 | -0.02475 | -0.00430 | 0.01197 | 0.10242 | 0.41202 | 0.36648 | 0.46130 | 0.00387 |
| R-col-pca-1 | 4687 | -0.01682 | -0.03327 | -0.00505 | 0.01771 | 0.09845 | 0.41278 | 0.36726 | 0.46207 | 0.00403 |
| R-col-pca-2 | 9374 | -0.01343 | -0.02617 | -0.00429 | 0.01360 | 0.10183 | 0.41204 | 0.36656 | 0.46132 | 0.00459 |
| R-col-pca-3 | 14061 | -0.01276 | -0.02511 | -0.00393 | 0.01252 | 0.10250 | 0.41199 | 0.36647 | 0.46121 | 0.00396 |
| R-col-pca-4 | 18748 | -0.01289 | -0.02480 | -0.00436 | 0.01207 | 0.10238 | 0.41196 | 0.36640 | 0.46128 | 0.00405 |
| R-col-pca-full | 98427 | -0.01285 | -0.02475 | -0.00430 | 0.01197 | 0.10242 | 0.41202 | 0.36648 | 0.46130 | 0.00387 |
| R-contrast | 4687 | -0.01668 | -0.02696 | -0.00775 | 0.01518 | 0.09858 | 0.41210 | 0.36627 | 0.46167 | 0.00500 |

ΔR² = R²(协变量加 MD 表征) − R²(仅协变量)。MAE 单位是原 GCC 分值，不是年。CI 是被试 bootstrap；repeat_sd 是 20 次重复交叉验证拆分的波动，不是 CI。先按被试平均 20 次 OOF 平方/绝对损失，未先平均预测。

ΔR²≤0 的点估计表示该表征在此运行中未改善仅协变量的预测；CI 跨 0 时不能确认稳定的增量，不能据此证明总体中不存在认知信息。

## 3 PCA3 与区域 profile 的 p 值

| analysis | representation | reference | test | margin | delta_r2_difference | ci_low | ci_high | eligible | p_bootstrap | p_holm_input | p_holm_38 | criterion_passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | -0.00894 | -0.02380 | 0.00166 | True | 0.89231 | 0.89231 | 1.00000 | False |
| without_thickness | R-col-pca-3 | R-reg-prof | superiority | 0.00000 | -0.00732 | -0.01980 | 0.00189 | True | 0.88131 | 0.88131 | 1.00000 | False |

- primary 仅协变量基线：OOF R²=0.10616，MAE=0.41009 GCC 单位。
- primary：合格表征中最高 ΔR² 为 R-reg-prof，-0.00575，95% CI [-0.00885, -0.00271]。这是描述性排序，未选择最终表征。
  PCA-3 − 区域 profile 的配对 ΔR² 差值为 -0.00894，95% CI [-0.02380, 0.00166]；单侧 bootstrap p=0.89231，Holm38 p=1.00000；优越性判据通过：False。
  所有表征的 ΔR² 点估计及当前条件 bootstrap CI 上界均低于 0；当前 MD+Ridge 没有改善仅协变量模型，不能据此声称总体中没有任何 MD–认知信息。PCA 对全列的非劣效也不构成正认知增量证据。
- without_thickness 仅协变量基线：OOF R²=0.11526，MAE=0.40797 GCC 单位。
- without_thickness：合格表征中最高 ΔR² 为 R-reg-prof，-0.00544，95% CI [-0.00854, -0.00261]。这是描述性排序，未选择最终表征。
  PCA-3 − 区域 profile 的配对 ΔR² 差值为 -0.00732，95% CI [-0.01980, 0.00189]；单侧 bootstrap p=0.88131，Holm38 p=1.00000；优越性判据通过：False。
  所有表征的 ΔR² 点估计及当前条件 bootstrap CI 上界均低于 0；当前 MD+Ridge 没有改善仅协变量模型，不能据此声称总体中没有任何 MD–认知信息。PCA 对全列的非劣效也不构成正认知增量证据。

检验效应为 ΔR²(PCA-3) − ΔR²(区域 profile)，正值有利于 PCA-3。原始 p 来自按被试配对的中心化单侧 bootstrap；不是把 20 次 CV 当作独立样本做 t 检验。CI 为 pointwise 95% 区间，Holm p 来自固定的 38 项比较族。

比较族含主分析及去厚度敏感性：每个分析 8 项相对区域均值、7 项相对区域 profile、4 项 PCA 对完整列的 ΔR² 非劣效，合计 38。未通过全部训练折 95% 方差门槛的 PCA 校正输入 p=1，不缩小族。PCA 非劣效边界 −0.01 仅用于 ΔR²，不用于 MAE。

### 厚度调整前后的表征优势

| representation | reference | metric | without_thickness_advantage | primary_with_thickness_advantage | advantage_reduction | ci_low | ci_high | fraction_reduction_descriptive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-col-pca-3 | R-reg-mean | delta_r2_advantage | -0.00556 | -0.00737 | 0.00181 | -0.00075 | 0.00505 | NA |
| R-col-pca-3 | R-reg-mean | mae_advantage_GCC_units | -0.00243 | -0.00292 | 0.00048 | -0.00024 | 0.00124 | NA |
| R-col-pca-3 | R-reg-prof | delta_r2_advantage | -0.00732 | -0.00894 | 0.00162 | -0.00132 | 0.00545 | NA |
| R-col-pca-3 | R-reg-prof | mae_advantage_GCC_units | -0.00282 | -0.00330 | 0.00048 | -0.00030 | 0.00132 | NA |
| R-contrast | R-reg-mean | delta_r2_advantage | -0.00948 | -0.01100 | 0.00151 | -0.00160 | 0.00431 | NA |
| R-contrast | R-reg-mean | mae_advantage_GCC_units | -0.00254 | -0.00326 | 0.00072 | -0.00002 | 0.00147 | NA |
| R-contrast | R-reg-prof | delta_r2_advantage | -0.01124 | -0.01257 | 0.00133 | -0.00166 | 0.00412 | NA |
| R-contrast | R-reg-prof | mae_advantage_GCC_units | -0.00293 | -0.00364 | 0.00071 | 0.00002 | 0.00143 | NA |

优势减少量为去厚度分析减去包含厚度的主分析，正值才表示加入厚度后优势缩小。比例只描述点估计；CI 用配对被试重抽样，不作因果或中介比例解释。

## 4 质控和限制

| analysis | representation | alpha_lower_fraction | alpha_upper_fraction | variance_gate_all_folds |
| --- | --- | --- | --- | --- |
| primary | R-reg-mean | 0.00000 | 0.72000 | True |
| primary | R-reg-prof | 0.00000 | 0.81000 | True |
| primary | R-col-mean | 0.06000 | 0.74000 | True |
| primary | R-col-full | 0.11000 | 0.73000 | True |
| primary | R-col-pca-1 | 0.08000 | 0.69000 | False |
| primary | R-col-pca-2 | 0.11000 | 0.72000 | False |
| primary | R-col-pca-3 | 0.11000 | 0.72000 | True |
| primary | R-col-pca-4 | 0.11000 | 0.73000 | True |
| primary | R-col-pca-full | 0.11000 | 0.73000 | True |
| primary | R-contrast | 0.08000 | 0.70000 | True |
| without_thickness | R-reg-mean | 0.00000 | 0.75000 | True |
| without_thickness | R-reg-prof | 0.00000 | 0.80000 | True |
| without_thickness | R-col-mean | 0.04000 | 0.77000 | True |
| without_thickness | R-col-full | 0.10000 | 0.76000 | True |
| without_thickness | R-col-pca-1 | 0.06000 | 0.71000 | False |
| without_thickness | R-col-pca-2 | 0.08000 | 0.75000 | False |
| without_thickness | R-col-pca-3 | 0.10000 | 0.75000 | True |
| without_thickness | R-col-pca-4 | 0.10000 | 0.76000 | True |
| without_thickness | R-col-pca-full | 0.10000 | 0.76000 | True |
| without_thickness | R-contrast | 0.06000 | 0.70000 | True |

- α 网格为 10⁻⁶–10⁸，共 29 个值，按认知的内层 MSE 重新选择。下界与上界命中分开报告；年龄模型的低 α 平台结论不能直接迁移到 GCC。
- 本次认知模型频繁命中 α 上界；更强惩罚的极限是 MD 权重趋零、回到仅协变量模型。本次没有根据结果继续扩网格，结论限定当前设定，不将小的负增量解释为总体中完全无认知信息。
- 每折 y 和 X 的协变量回归均仅拟合训练集，预测加回训练折的协变量预测；年龄不会作为 MD 惩罚特征，GCC 也不用于估计 PCA 基。
- 源输入沿用既有清洗与缺失结构，固定保留原 CN196，包括 D0271/D0285。P3/P4 并入 P1 的协议规则不变。
- GCC 源字段是 Global_Cognition_Composite；MoCA 本次未运行。未做结局截尾、极端值排除或认知分数填补。
- Bootstrap CI 条件于现有 OOF 拟合，没有每次重新训练。这是已见年龄结果后开展的探索性认知分析，不称为原始盲预注册。
- 没有运行规范模型或个体偏离评分，也没有自动选定 PCA-3。

## 5 新增文件

- config_cognition_gcc.json、run_cognition_gcc_array.sbatch：认知结局、协变量、混合深度和推断配置。
- scripts/run_cognition_gcc.py、validate_cognition_gcc.py、summarize_cognition_gcc.py、report_cognition_gcc.py。
- outputs/cognition_inputs/：按原顺序合并的 GCC、访视键和输入 SHA256。
- outputs/ridge_cognition_gcc/、outputs/summary_cognition_gcc/：独立 OOF、完整内层曲线、折、PCA 方差、指标、p 值、图与元数据。
- reports/step1_cognition_gcc_report.md：本报告。
