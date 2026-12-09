# 完整深度表征与中间深度 contrast 的并列表

按请求重新整理既有年龄预测结果：R-contrast 使用 20–80%，其他表征使用完整 0–100% 的 21 深度。固定 Figure 5 CN196，原嵌套 Ridge 的 29 点扩展 α 网格结果；不改成 alpha0，不重新训练，不覆盖原分析。

## 主分析

| representation | depth_range | features | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | mae | variance_gate_all_folds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-reg-mean | 0–100% | 68 | 0.41661 | 0.32225 | 0.51381 | 6.20460 | True |
| R-reg-prof | 0–100% | 1428 | 0.47987 | 0.37793 | 0.58208 | 5.79984 | True |
| R-col-mean | 0–100% | 4687 | 0.50561 | 0.42599 | 0.59276 | 5.61200 | True |
| R-col-full | 0–100% | 98427 | 0.51943 | 0.43151 | 0.61066 | 5.54073 | True |
| R-col-pca-1 | 0–100% | 4687 | 0.48480 | 0.40522 | 0.57112 | 5.74384 | False |
| R-col-pca-2 | 0–100% | 9374 | 0.51675 | 0.42633 | 0.60985 | 5.53845 | False |
| R-col-pca-3 | 0–100% | 14061 | 0.52010 | 0.43134 | 0.61200 | 5.52996 | True |
| R-col-pca-4 | 0–100% | 18748 | 0.51941 | 0.43085 | 0.61102 | 5.53872 | True |
| R-col-pca-full | 0–100% | 98427 | 0.51943 | 0.43151 | 0.61066 | 5.54073 | True |
| R-contrast | 20–80% | 4687 | 0.47495 | 0.35405 | 0.58255 | 5.86936 | True |

R-contrast 为每个 ico4 节点的 mean(log MD[4–7]) − mean(log MD[13–16])，两块端点均包含。所有其他均值、profile 和 PCA 都来自 21 深度模型。

PCA-1 与 PCA-2 在完整 21 深度下未通过全部训练折的 95% 方差门槛，仅描述；此前 13 深度 PCA-2 通过门槛的结论不能直接沿用。

## PCA3 与区域 profile 的相关性

| analysis | comparison | n_subjects | prediction_aggregation | pearson_r | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| primary | pca3_vs_regional_profile_predictions | 196 | mean of 20 repeated OOF predictions per subject | 0.95609 | 0.93979 | 0.97046 |
| primary | pca3_prediction_vs_age | 196 | mean of 20 repeated OOF predictions per subject | 0.74432 | 0.68736 | 0.79657 |
| primary | regional_profile_prediction_vs_age | 196 | mean of 20 repeated OOF predictions per subject | 0.71059 | 0.64032 | 0.77499 |

两模型均使用完整 21 深度。主相关性先对每位被试的 20 次 OOF 预测取平均，再对 196 位被试计算 Pearson r；CI 是按被试 bootstrap 10,000 次，未把 3,920 个重复预测当独立样本。另保存每次重复分别计算的 r，以显示拆分稳定性。

r 只描述预测的一致性或与年龄的相关，不是模型优劣检验。表中 ΔR² 沿用原分析按重复 OOF 损失汇总的定义，不按这里的 r² 换算。

## 厚度敏感性

| representation | depth_range | features | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | mae | variance_gate_all_folds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-reg-mean | 0–100% | 68 | 0.18965 | 0.11023 | 0.27021 | 5.90017 | True |
| R-reg-prof | 0–100% | 1428 | 0.25289 | 0.16050 | 0.34788 | 5.55716 | True |
| R-col-mean | 0–100% | 4687 | 0.24502 | 0.17492 | 0.32376 | 5.58407 | True |
| R-col-full | 0–100% | 98427 | 0.27104 | 0.19273 | 0.35759 | 5.38575 | True |
| R-col-pca-1 | 0–100% | 4687 | 0.22979 | 0.16364 | 0.30457 | 5.66361 | False |
| R-col-pca-2 | 0–100% | 9374 | 0.26293 | 0.18520 | 0.34914 | 5.42607 | False |
| R-col-pca-3 | 0–100% | 14061 | 0.27090 | 0.19200 | 0.35809 | 5.38373 | True |
| R-col-pca-4 | 0–100% | 18748 | 0.27071 | 0.19223 | 0.35757 | 5.38689 | True |
| R-col-pca-full | 0–100% | 98427 | 0.27104 | 0.19273 | 0.35759 | 5.38575 | True |
| R-contrast | 20–80% | 4687 | 0.24485 | 0.15106 | 0.33850 | 5.52997 | True |

| analysis | comparison | n_subjects | prediction_aggregation | pearson_r | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| thickness_adjusted | pca3_vs_regional_profile_predictions | 196 | mean of 20 repeated OOF predictions per subject | 0.96456 | 0.94889 | 0.97649 |
| thickness_adjusted | pca3_prediction_vs_age | 196 | mean of 20 repeated OOF predictions per subject | 0.74879 | 0.68686 | 0.80292 |
| thickness_adjusted | regional_profile_prediction_vs_age | 196 | mean of 20 repeated OOF predictions per subject | 0.73836 | 0.67463 | 0.79498 |

## 范围与来源

这是请求的混合深度并列视图，不将旧全深度 Holm34 或全中间深度 Holm38 的 p 值移植为新混合比较族的检验结果。没有新增优越性或非劣效声明。
完整深度来源为 outputs/summary_expanded/；contrast 来源为 outputs/summary_depth2080/。原清洗及缺失结构均保持。

本目录保存两种分析的完整指标、相关性及 CI、每次重复 r、196 人平均 OOF 预测和输入 SHA256。
