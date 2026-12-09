> 状态：候选，待确认。原窄网格分析；主要指标与比较族的修订见 [review_and_rerun_record.md](review_and_rerun_record.md)。本报告保留为历史结果，不作为最终表征选择依据。

# Step 1: log-MD representation age prediction

## 1. 做了什么
- 固定 Figure 5 CN196，年龄 28–78 岁；不分析认知。
- 9 个表征，共用 20 次重复的外层 5 折和内层 5 折；内层 MSE 选 Ridge α。
- 主分析协变量为性别、P2 vs 其他协议、覆盖率；厚度既不作为协变量，也不作为特征。
- 厚度敏感性分析另加全局平均厚度；先 log 后空间/深度平均，全部拟合变换限训练折。
- 每个被试先平均 20 次 OOF 损失，再按被试配对 bootstrap 10,000 次；重复间波动仅为稳定性描述。

## 2. 关键结果

| analysis | representation | mae | mae_ci_low | mae_ci_high | mae_repeat_sd | r2 | delta_r2 | delta_r2_ci_low | delta_r2_ci_high | delta_r2_repeat_sd | variance_gate_all_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-reg-mean | 6.2046 | 5.5433 | 6.9022 | 0.1377 | 0.4238 | 0.4166 | 0.3223 | 0.5138 | 0.0207 | True |
| primary | R-reg-prof | 5.7398 | 5.1193 | 6.3930 | 0.1280 | 0.4966 | 0.4894 | 0.3760 | 0.5984 | 0.0263 | True |
| primary | R-col-mean | 5.6120 | 4.9840 | 6.2608 | 0.0889 | 0.5128 | 0.5056 | 0.4260 | 0.5928 | 0.0146 | True |
| primary | R-col-full | 5.5404 | 4.9257 | 6.1744 | 0.0762 | 0.5267 | 0.5195 | 0.4316 | 0.6108 | 0.0142 | True |
| primary | R-col-pca-1 | 5.7415 | 5.1006 | 6.4015 | 0.0749 | 0.4925 | 0.4852 | 0.4054 | 0.5715 | 0.0139 | False |
| primary | R-col-pca-2 | 5.5370 | 4.9250 | 6.1748 | 0.0768 | 0.5242 | 0.5170 | 0.4265 | 0.6101 | 0.0147 | False |
| primary | R-col-pca-3 | 5.5293 | 4.9160 | 6.1642 | 0.0775 | 0.5275 | 0.5202 | 0.4315 | 0.6122 | 0.0143 | True |
| primary | R-col-pca-4 | 5.5379 | 4.9236 | 6.1730 | 0.0767 | 0.5268 | 0.5196 | 0.4310 | 0.6111 | 0.0142 | True |
| primary | R-col-pca-full | 5.5404 | 4.9257 | 6.1744 | 0.0762 | 0.5267 | 0.5195 | 0.4316 | 0.6108 | 0.0142 | True |
| thickness_adjusted | R-reg-mean | 5.9002 | 5.2622 | 6.5846 | 0.1626 | 0.4651 | 0.1897 | 0.1102 | 0.2702 | 0.0177 | True |
| thickness_adjusted | R-reg-prof | 5.4785 | 4.8981 | 6.1021 | 0.1664 | 0.5395 | 0.2641 | 0.1620 | 0.3667 | 0.0251 | True |
| thickness_adjusted | R-col-mean | 5.5841 | 4.9775 | 6.2184 | 0.1238 | 0.5204 | 0.2450 | 0.1749 | 0.3238 | 0.0158 | True |
| thickness_adjusted | R-col-full | 5.3827 | 4.7831 | 6.0027 | 0.0940 | 0.5468 | 0.2714 | 0.1929 | 0.3580 | 0.0141 | True |
| thickness_adjusted | R-col-pca-1 | 5.6540 | 5.0317 | 6.3070 | 0.1173 | 0.5066 | 0.2312 | 0.1643 | 0.3070 | 0.0154 | False |
| thickness_adjusted | R-col-pca-2 | 5.4191 | 4.8139 | 6.0526 | 0.0970 | 0.5391 | 0.2637 | 0.1858 | 0.3503 | 0.0149 | False |
| thickness_adjusted | R-col-pca-3 | 5.3802 | 4.7793 | 6.0018 | 0.0950 | 0.5467 | 0.2713 | 0.1924 | 0.3585 | 0.0144 | True |
| thickness_adjusted | R-col-pca-4 | 5.3838 | 4.7831 | 6.0049 | 0.0943 | 0.5465 | 0.2710 | 0.1925 | 0.3579 | 0.0142 | True |
| thickness_adjusted | R-col-pca-full | 5.3827 | 4.7831 | 6.0027 | 0.0940 | 0.5468 | 0.2714 | 0.1929 | 0.3580 | 0.0141 | True |

MAE CI 为被试 bootstrap；MAE SD 为 20 次重复的标准差。R² 根据重复 OOF 的平均平方损失计算，未先对预测求平均。

### 厚度敏感性（调整后 MAE − 主分析 MAE）

| representation | mae_adjusted_minus_primary | ci_low | ci_high |
| --- | --- | --- | --- |
| R-reg-mean | -0.3044 | -0.6321 | 0.0201 |
| R-reg-prof | -0.2613 | -0.5267 | 0.0062 |
| R-col-mean | -0.0279 | -0.3732 | 0.3181 |
| R-col-full | -0.1577 | -0.4831 | 0.1678 |
| R-col-pca-1 | -0.0874 | -0.4593 | 0.2826 |
| R-col-pca-2 | -0.1178 | -0.4388 | 0.2019 |
| R-col-pca-3 | -0.1491 | -0.4731 | 0.1750 |
| R-col-pca-4 | -0.1541 | -0.4786 | 0.1701 |
| R-col-pca-full | -0.1577 | -0.4831 | 0.1678 |

## 3. 按判断标准得出的结论

年龄为主要结局后，以相对区域均值的 MAE 降低判定优越性；PCA 相对全列的 R² −0.01 非劣效边界保留为辅助判据。
正式比较要求所有内外层训练折均通过 95% 方差门槛；未通过的 k 只作描述。每个分析内部对合格优越性及非劣效检验一起做 Holm 校正。

- **primary**：合格表征中最低 MAE 为 R-col-pca-3，5.529 年（95% CI 4.916–6.164）。
  优于区域均值且通过 Holm：['R-reg-prof', 'R-col-mean', 'R-col-full', 'R-col-pca-3', 'R-col-pca-4']；PCA 达到辅助非劣效判据：['R-col-pca-3', 'R-col-pca-4']。
  未在所有内外训练折通过 95% 重建门槛、只作描述：['R-col-pca-1', 'R-col-pca-2']。
- **thickness_adjusted**：合格表征中最低 MAE 为 R-col-pca-3，5.380 年（95% CI 4.779–6.002）。
  优于区域均值且通过 Holm：['R-reg-prof', 'R-col-mean', 'R-col-full', 'R-col-pca-3', 'R-col-pca-4']；PCA 达到辅助非劣效判据：['R-col-pca-3', 'R-col-pca-4']。
  未在所有内外训练折通过 95% 重建门槛、只作描述：['R-col-pca-1', 'R-col-pca-2']。

| analysis | representation | reference | test | estimate | ci_low | ci_high | eligible | p_bootstrap | p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | R-reg-prof | R-reg-mean | MAE_superiority | -0.4648 | -0.8303 | -0.1060 | True | 0.0061 | 0.0061 |
| primary | R-col-mean | R-reg-mean | MAE_superiority | -0.5926 | -0.9280 | -0.2731 | True | 0.0003 | 0.0007 |
| primary | R-col-full | R-reg-mean | MAE_superiority | -0.6642 | -1.0324 | -0.2971 | True | 0.0001 | 0.0007 |
| primary | R-col-pca-1 | R-reg-mean | MAE_superiority | -0.4631 | -0.8118 | -0.1303 | False | 0.0047 | NA |
| primary | R-col-pca-1 | R-col-full | R2_noninferiority_margin_0.01 | -0.0343 | -0.0729 | 0.0101 | False | 0.8777 | NA |
| primary | R-col-pca-2 | R-reg-mean | MAE_superiority | -0.6676 | -1.0457 | -0.2886 | False | 0.0001 | NA |
| primary | R-col-pca-2 | R-col-full | R2_noninferiority_margin_0.01 | -0.0025 | -0.0097 | 0.0047 | False | 0.0208 | NA |
| primary | R-col-pca-3 | R-reg-mean | MAE_superiority | -0.6753 | -1.0464 | -0.3058 | True | 0.0001 | 0.0007 |
| primary | R-col-pca-3 | R-col-full | R2_noninferiority_margin_0.01 | 0.0007 | -0.0007 | 0.0021 | True | 0.0001 | 0.0007 |
| primary | R-col-pca-4 | R-reg-mean | MAE_superiority | -0.6667 | -1.0377 | -0.2983 | True | 0.0001 | 0.0007 |
| primary | R-col-pca-4 | R-col-full | R2_noninferiority_margin_0.01 | 0.0000 | -0.0007 | 0.0007 | True | 0.0001 | 0.0007 |
| thickness_adjusted | R-reg-prof | R-reg-mean | MAE_superiority | -0.4217 | -0.7796 | -0.0646 | True | 0.0109 | 0.0218 |
| thickness_adjusted | R-col-mean | R-reg-mean | MAE_superiority | -0.3161 | -0.6181 | -0.0350 | True | 0.0206 | 0.0218 |
| thickness_adjusted | R-col-full | R-reg-mean | MAE_superiority | -0.5175 | -0.8529 | -0.1970 | True | 0.0012 | 0.0060 |
| thickness_adjusted | R-col-pca-1 | R-reg-mean | MAE_superiority | -0.2461 | -0.5732 | 0.0603 | False | 0.0705 | NA |
| thickness_adjusted | R-col-pca-1 | R-col-full | R2_noninferiority_margin_0.01 | -0.0401 | -0.0723 | -0.0049 | False | 0.9660 | NA |
| thickness_adjusted | R-col-pca-2 | R-reg-mean | MAE_superiority | -0.4810 | -0.8247 | -0.1529 | False | 0.0028 | NA |
| thickness_adjusted | R-col-pca-2 | R-col-full | R2_noninferiority_margin_0.01 | -0.0077 | -0.0149 | -0.0007 | False | 0.2557 | NA |
| thickness_adjusted | R-col-pca-3 | R-reg-mean | MAE_superiority | -0.5199 | -0.8575 | -0.1964 | True | 0.0013 | 0.0060 |
| thickness_adjusted | R-col-pca-3 | R-col-full | R2_noninferiority_margin_0.01 | -0.0001 | -0.0012 | 0.0011 | True | 0.0001 | 0.0007 |
| thickness_adjusted | R-col-pca-4 | R-reg-mean | MAE_superiority | -0.5164 | -0.8529 | -0.1940 | True | 0.0013 | 0.0060 |
| thickness_adjusted | R-col-pca-4 | R-col-full | R2_noninferiority_margin_0.01 | -0.0003 | -0.0009 | 0.0002 | True | 0.0001 | 0.0007 |

只有相应 CI 越过预设边界且 Holm p < 0.05 才宣布成立。CI 包含 0 仅表示未检出差异，不证明等效；特征较少可作为操作选择，但不据此声称信息量等同。

## 4. 异常或需要决定的问题

- 实际协议：{'P1': 100, 'P2': 95, 'P4': 1}；P3/P4 按确认并入 P1。
- 固定 Figure 5 名单包含后续曾排除的 D0271、D0285；本次保留。原始年龄为 QIAL 匹配临床访视年龄。
- 与旧 Figure 5 的数值比较需考虑本次 log 变换、协变量处理、α 网格和重复折设计不同。
- 本分析的 pooling 指固定 DK 区域平均；没有叠加空间邻域平滑或规范模型参数池化。
- PCA 是所有训练被试/节点共享的深度基，不保证 PC1/PC2 必然对应“水平/梯度”。保留 k 为预设 1–4，不用测试集选择 k。
- **α 端点情况：主分析全列下界 0.001 命中 97%、上界 1000 命中 3%；PCA-3 分别为 95% 和 3%。** 多数折接近无正则化，不能据此判断普遍需要更强正则化。候选结论条件于当前网格；后续可预先标记双向扩展网格的敏感性分析。本次未根据已见结果修改主要分析。
- 区域 profile 有 97% 的外层折命中 α 上界，提示其最优值可能在当前网格之外；各表征最终排序仍需扩展网格敏感性确认。
- 全 21 PC 数值恒等性由独立显式投影测试验证；正式运行复用等价全列核，避免重复求解。
- PLS/弹性网络与不取 log 的 MD 敏感性尚未运行；按要求在主要分析及必须的厚度敏感性完成后停止。
- Bootstrap CI 条件于已拟合 OOF 模型，不包含每次 bootstrap 重新训练的不确定性。

## 5. 新增或修改的文件

- scripts/prepare_inputs.py、run_analysis.py、test_pipeline.py、validate_real_inputs.py、validate_outputs.py、summarize.py；run_array.sbatch、config.json。
- outputs/inputs/：固定名单、log 表征、输入 SHA256 和来源。
- outputs/ridge/：各重复 OOF、内外层拆分、PCA 方差、运行元数据。
- outputs/summary/：指标、配对比较、厚度差异、图及汇总元数据。
- reports/step1_report.md：本报告。
