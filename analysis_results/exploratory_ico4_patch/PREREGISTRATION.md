# SS-E1 (spatial-scale exploratory 1): ico4 patch-mean representation

Registered 2026-12-02, before any SS-E1 computation. Source: `docs/ico4_patch_mean_instructions_for_claude_code.md` (v2); sections 2–5 verbatim below.

## Disclosure

本探索性分析在看到 `spatial_scale_unified` 中 log MD 前七个尺度的结果之后提出，用于区分点采样与区域平均之间的降噪差异。它不进入预注册比较族，也不用于任何模型或表征的选择。

Figure 5 补充材料中已有 patch 平均的预测结果，设定为：原始 MD（非 log）在 patch 内取平均；196 人；Figure 5 主分析的共享嵌套折（单次外层划分）、折内中位数填补、标准化、21 点 α 网格（10⁻⁴–10⁶）、LSQR Ridge；指标为 OOF MAE 和 Pearson r；10,000 次配对 bootstrap（种子 20261028）。结果：ico4 点采样 MAE 5.291、patch 平均 MAE 5.387，ΔMAE（patch − 点采样）= +0.097（95% CI −0.063 至 +0.260，双侧 p = 0.24）；r 0.761 对 0.756。这些结果在本注册之前已被查看。

## Step 1a findings (existing code, before computing)

- Partition in `figure5/supplement/patch_test/scripts/build_ico4_patch_mean_features.py`: multi-source Dijkstra on the fsaverage `white` mesh (exact mesh-edge lengths); candidate centres = the retained ico4 analysis nodes of that hemisphere (4,687 in total, not all 2,562 per hemisphere); only vertices inside the template cortical analysis mask are assigned; ties broken by the lower centre index; every centre owns itself.
- Interpretation of test 1 for this partition: every valid (masked) vertex belongs to exactly one patch, and patch sizes sum to the number of masked vertices of the hemisphere (unmasked vertices are not assigned). If the user reads test 1 as covering all 163,842 vertices, the sphere-based fallback rule is used instead.
- The partition is reused; values are recomputed as nanmean(log MD) (the earlier run averaged raw MD).

## 2. 数据与 patch 定义

**数据来源**：与 `spatial_scale_unified` 相同，即每个被试的 `fsaverage_result/columns/<ID>/profiles/<ID>_{lh,rh}_md_profiles.npz`。每个 fsaverage 顶点（共 163,842 个）有一条 21 层的 column。只使用同时满足 `in_analysis_mask` 和 `column_valid` 的顶点。

**patch 划分**：
- **复用** `build_ico4_patch_mean_features.py` 的 geodesic Voronoi 划分（模板固定，所有被试相同），以保持与 Fig 5 补充分析一致。
- 如果该脚本不满足第 5 节的测试 1 或测试 2，就改用备选规则：在 fsaverage 的 `sphere` 上把每个顶点分配给欧氏距离最近的 ico4 顶点。候选为该半球全部 2,562 个 ico4 顶点，包括内侧壁上的顶点。报告具体用的是哪一种。
- 左右半球分别处理，只保留属于 4,687 个分析节点的 patch，节点顺序与 `X_ico4_md.npy` 一致。
- 记录每个 patch 的总顶点数、有效顶点数，以及 DK 纯度（多数 DK 标签所占比例）。

**取值**：对每个被试、每个 patch、每个深度，先对每个有效顶点取 log MD，再求平均（`nanmean(log MD)`），与 `prepare_features.py` 中区域值的算法相同。
- 某被试某 patch 的有效顶点少于该 patch 总顶点数的 25%，或少于 5 个时，该值记为 NaN，在训练折内按现有方式填补。
- 报告 NaN 的比例。

## 3. 表征与模型

**新表征**（全部 21 层，log MD）：
- ico4 patch 平均的完整列（4,687 × 21）
- ico4 patch 平均的列均值（每个节点取 21 层的平均）
- ico4 patch 平均的 PCA-3（在训练折内估计）

**设定**：与 `spatial_scale_unified` 完全一致，包括人数（196）、折、种子、20 次重复、α 网格及扩展规则、协变量、缺失值处理，以及 10,000 次配对 bootstrap（固定种子）。
- 从 `spatial_scale_unified` 的配置文件中**只读**读取这些设定，复制到本任务的配置里，并记录原配置的哈希值。
- 如果之后统一到 193 人，再补跑 193 人的版本。

**运行顺序**：特征构建和本任务自己的 Ridge 现在就可以运行。第 4 节的配对比较要等 `spatial_scale_unified` 的 summary（作业 372597）完成，再只读读取它保存的逐被试 OOF 损失。如果它没有保存逐被试损失，先报告，不要自行重跑它的表征。

## 4. 比较（只作描述，不做 Holm 校正）

以下配对差值都报告点估计、95% CI、单侧 p，以及最小可检测效应（MDE ≈ 2.49 × bootstrap SE）：
1. ico4 patch 平均 − ico4 点采样（完整列、列均值、PCA-3 分别比较）
2. ico4 patch 平均 − DK profile
3. ico4 patch 平均 − Schaefer 400 profile
4. ico4 patch 平均 − ico5 点采样；如果已经完成，再减完整 fsaverage 点采样

**事先写定的解释**：
- 第 1 项的 CI 下限 > 0 时，写“对 ico4 patch 取平均提高了年龄信息，说明点采样存在可利用的噪声”。CI 跨零时，写“未检测到平均带来的提升”。
- 第 2、3 项只用于回答一个问题：在两边都取平均的前提下，column 级的空间粒度与区域相比如何。它们不改写主分析中的任何结论。

## 5. 测试（放在 `tests/`）

1. **覆盖**：每个有效顶点只属于一个 patch；各 patch 的顶点数之和等于该半球的顶点总数。
2. **退化为点采样**：每个 patch 只保留 ico4 顶点本身时，结果必须与 `X_ico4_md.npy` 的 log 值完全一致（最大差 < 1e-10）。
3. **常数场**：输入常数 log MD 时，每个 patch 的平均都等于该常数。
4. **全局一致**：对每个被试、每个深度，按有效顶点数加权的 patch 平均等于所有有效顶点的直接平均（相对差 < 1e-10）。
5. **smoke**：先用 5 名被试、1 个半球跑通，再用 sbatch 提交完整任务。
