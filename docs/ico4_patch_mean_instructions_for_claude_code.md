# ico4 patch 平均表征：Claude Code 任务说明（探索性 SS-E1，2026-12-02，v2）

> **用法**：把本文件放在仓库的 `docs/ico4_patch_mean_instructions_for_claude_code.md`，然后告诉 Claude Code：
> “阅读 docs/ico4_patch_mean_instructions_for_claude_code.md。先完成第 1 步并提交，再开始计算。在每个 STOP 点停下，按 docs/figure6_modeling_instructions_for_claude_code.md 第 5 节的格式报告。”
>
> **禁止事项**：
> - 不改动 Figure 4 的文件或任务。
> - 不改动 `analysis_results/spatial_scale_unified/` 中的任何文件或作业。它由另一个会话负责，只能在它的 summary（作业 372597）完成后只读读取。
> - 不修改已冻结的输出。M01u、Fig 6、Fig 7 的输入保持不变，仍使用 ico4 点采样。
>
> **v2 改动**：
> - 复用已有的 patch 代码；
> - 输出目录移出 `spatial_scale_unified`；
> - 预注册改为写在本任务自己的文件里，编号 SS-E1，避免与尚未登记的 R8–R10 编号冲突；
> - 配对比较等 `spatial_scale_unified` 的 summary 完成后再做。

## 0. 目的

ico3、ico4、ico5 和完整 fsaverage 都是**点采样**：每个节点只取自己所在顶点的那一条 column。DK 和 Schaefer 的区域值则是许多全分辨率顶点的平均。所以，区域与网格之间的比较同时混入了“空间粒度”和“平均降噪”两个因素。

本任务构造 **ico4 patch 平均**表征：每个 ico4 节点取其所辖 patch 内全部有效顶点的平均。把它与点采样比较，可以把“平均降噪”和“空间粒度”分开。

**性质**：探索性。本分析是在看过 `spatial_scale_unified` 的部分结果之后加入的，不进入 32 项比较族，也不参与任何选择。

## 1. 先查已有工作，再做预注册（不计算）

**1a. 检查已有的 patch 代码和结果**

已有脚本：`analysis_results/figure5/supplement/patch_test/scripts/build_ico4_patch_mean_features.py`（template-fixed ico4 geodesic Voronoi patch-mean）。请报告：
- patch 的划分规则：在哪个表面上计算测地距离，最近节点的候选集合是什么；
- 该目录下是否已经有 patch 平均的预测结果。如果有，列出指标，以及当时用的设定（MD 尺度、人数、交叉验证方式）。

**1b. 预注册与披露**

新建 `analysis_results/exploratory_ico4_patch/PREREGISTRATION.md`，登记为 **SS-E1**（spatial-scale exploratory 1）。原样写入本文件第 2–5 节，并加上披露语句：

> “本探索性分析在看到 `spatial_scale_unified` 中 log MD 前七个尺度的结果之后提出，用于区分点采样与区域平均之间的降噪差异。它不进入预注册比较族，也不用于任何模型或表征的选择。”

如果 1a 发现 `figure5/supplement/patch_test` 已有预测结果，把下面这句也写进披露：

> “Figure 5 补充材料中已有 patch 平均的预测结果，设定为 ……（按实际填写），这些结果在本注册之前已被查看。”

提交后再开始计算。

**STOP 1**：报告 1a 的结果和提交的哈希值。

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

## 6. 输出

目录：`analysis_results/exploratory_ico4_patch/`
- `PREREGISTRATION.md`（SS-E1）
- `patch_assignment_{lh,rh}.npz`：每个顶点所属的 ico4 节点、patch 大小、DK 纯度
- `X_ico4_patchmean_log.npy` 以及 NaN 比例表
- 指标表和配对比较表（CSV，附 README）
- `run_metadata.json`：配置哈希、`spatial_scale_unified` 配置的哈希、git commit、时间戳、人数

## 7. STOP 2

报告：
- patch 大小的分布（中位数和范围）和 DK 纯度
- 用的是哪种划分规则
- NaN 比例
- 测试结果
- 第 4 节的全部配对差值

是否把 patch 平均作为 M01u 的敏感性分析，等看完结果后再讨论，不在本任务内进行。
