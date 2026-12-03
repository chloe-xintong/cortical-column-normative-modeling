- R1（分布形式）：若 D（log 高斯）相对 B（warped）的 ΔMLL 的 95% CI 上界 < 0.01，且 D 的上下尾比例都在 1.5%–3.5% 之间，则选 D；否则选 B，并停下来讨论池化和 PCA 的实现方式。
- R2（PCA 基）：若 Fig 3 基 {u0..u3} 对被试间残差方差的解释比例 ≥ 直接残差 PCA 前 4 个成分的 95%（相对值），则用 Fig 3 基；否则用残差 PCA 基，并在文中说明。
- R3（空间池化）：若 M01−M00 的 ΔMLL 95% CI 完全 < 0，且 M01 的 ±2 覆盖率与 95.45% 的偏差不大于 M00，则采用池化；否则以 M00 为主模型，池化作为敏感性分析。
- R4（PCA）：若 M10−M00（或采用池化时 M11−M01）的 ΔMLL 95% CI 上界 < 0.01（非劣效），则采用 PCA 版本（因为它额外提供整列偏离指标）；否则不采用。
- 所有规则只在留出数据的结果上判断一次，不根据结果修改网格、阈值或规则。

## Amendment (2026-11-25): older-CN scoring if R1 selects B

Task 2 retains participant LOO and the original R1 rule. If R1 selects B,
stage-two older controls use a shared, fixed-seed (196), age- and sex-stratified
five-fold out-of-fold design for all compared models. Within each sex, sort
participants by age and randomly distribute each consecutive block of five
across the folds. Patients are scored with each model fit to the full set of
156 older controls, using available data at each position.

This amendment was made before viewing the full-cohort Task 2 B MLL or the
formal R1 result. Earlier B smoke and historical results were already known.
The change reduces computational cost and matches the five-fold design of
the prior Figure 6 analysis. It does not enter R1.

## Amendment: spatial pooling decisions after Stop 2

- **R5：** Z 层（老年 CN，log 尺度，age + sex + thickness）是否池化，由任务 5 中训练样本量最大时 M01 − M00 的 ΔMLL 决定：95% CI 完全小于 0 则采用，带宽在每个训练集内用嵌套交叉验证选择；否则不采用。
- **R6（平滑偏差）：** 主模型仍为 M01。如果 |z̄| > 0.5 的 node 比例超过 1%，或者 Var(z̄_M01) − Var(z̄_M00) 超过 0.25 × (1/37)，则增加“截距不平滑、斜率和方差平滑”的敏感性分析，并在 T 图上并列展示。

## Amendment A1 (2026-11-25): main young-reference model changed to M01u

**时间与依据。** 本修正在任务 5、任务 6 以及任何下游结果（T/Z 图、组间差异、认知分析）产生之前做出。依据只有两项：预注册的 R6 诊断和年轻组嵌套 LOO 的 MLL 等价性，均来自修正截距中心化缺陷后的任务 4 重跑（`outputs/task4_log_corrected/`，提交 b143897）。

**主模型改为 M01u：**
- log(MD) ~ sex + thickness，协变量按 node 训练样本均值中心化；
- 截距不平滑（= 该 node 的 ȳᵢ）；
- 斜率和 log 残差方差用测地高斯核平滑；
- 带宽按嵌套 LOO 选择（结果为 5 mm）；
- 方差不做 digamma 偏差校正。

**敏感性分析：**
- M01：截距同时平滑，即 Σⱼ wᵢⱼ ȳⱼ / Σⱼ wᵢⱼ；
- 加了 log 方差偏差校正的版本。

**理由：**
- (a) M01 − M01u 的 ΔMLL 为 −0.0009 [−0.0036, +0.0019]，二者等价。
- (b) R6 诊断显示，截距平滑会在 T 图上引入随折叠分布的系统偏差，表现为中央沟条纹和 mask 边缘效应，中心化不能消除。修正后，M01 相对纯抽样噪声的超额方差在外层和中层为 0.011–0.012，|z̄| > 0.5 的比例为噪声期望的 10 倍以上。
- (c) 相邻 node 共用同一批参与者，s² 彼此相关，实际池化效果有限，完全池化极限的方差校正会过度校正。不校正版本的 ±2 覆盖率为 95.45%，MLL 也略好（M01 校正版 − 不校正版 = +0.0012 [−0.0003, +0.0025]）。

**R5 同步修改。** Z 层（老年 CN）如果池化，同样采用 M01u 类型：截距不平滑，斜率和 log 方差平滑，不做方差校正。R5 的判断标准（训练样本量最大时 ΔMLL 的 95% CI 完全小于 0）和带宽的嵌套选择方式不变。

**关于 R6 原判断依据的补充说明（R6 原文不改）：**
- R6 用 Var(z̄_M01) − Var(z̄_M00) 衡量平滑偏差。但 M00 中 OLS 残差之和为 0，年轻组 LOO z 的 node 均值 z̄ 按构造约等于 0，因此该对比实际上是拿 M01 和 0 比，而不是和抽样噪声比。
- 只要截距被平滑，即使完全没有系统偏差，每个 node 自身的抽样误差 ȳᵢ − μᵢ 也会进入 z̄。单个深度上其方差约为 1/37 ≈ 0.027，远高于阈值 0.25/37 ≈ 0.0068，所以 R6 的方差条件在纯噪声下也会触发。
- 本修正不依赖该条件，依据的是相对纯抽样噪声参照的超额方差、|z̄| > 0.5 比例与噪声期望之比，以及空间结构（条纹和 mask 边缘）。
- 截距不平滑的模型（M00、M01u）的 z̄ 同样按构造约为 0，这项检查无法检测其偏差，因此另做斜率平滑偏差检查，只报告，不设规则。

## Amendment A2 (2026-11-25): patients scored with the 5 mm Z-layer model

**时间与依据。** 本修正在任何人查看 Z 层患者结果之前做出。依据是任务 6 的带宽选择（`outputs/task6/z_layer/selected_bandwidths.csv`，提交 4d98df7）：
- 老年 CN 的 5 折 OOF 全部选择 5 mm；
- 全部 156 人拟合（用于给患者打分）时，内层 5 折选择 3 mm，但 3 mm 与 5 mm 的内层 MLL 分别为 −7.3335 和 −7.3334，实际为平局。

**修改：** 患者（以及之后补打分的非 CN 参与者）用全部 156 名老年 CN 拟合的 Z 层模型打分，带宽固定为 5 mm，与 CN 的 OOF 模型一致。模型其余部分不变：log MD ~ age + sex + thickness，按 node 中心化，截距不平滑，斜率和 log 方差平滑，不做方差校正。按原规则选出的 3 mm 版本作为敏感性分析。

**理由：** 组间比较要求两组用同样的方法打分。如果 CN 用 5 mm 模型、患者用 3 mm 模型，两组之间的差异可能部分来自平滑程度不同。在 MLL 平局时，这个理由更重要。

**披露：** 任务 6 停止点汇报（`outputs/reports/task6_report.md`）包含按诊断分组的 **T 层**分布，其中有 AD 和 MCI 的 T 值。这些数据在 R7 提交前已被看到。Z 层的患者结果此前没有人看过。R7 中另有完整披露。

## R7 (2026-11-25): Figure 7 analysis plan

以下为研究者转发的 R7 原文，逐字写入。其第 1 节与已提交的修正 A2（b9f22c9）内容一致。

R7：Figure 7 分析预注册（以及修正 A2）

状态：草案，待研究者与导师确认后，原文写入 analysis_results/figure6_modeling/PREREGISTRATION.md 并提交。提交之前不得运行任何 Fig 7 正式分析。

0. 披露
R7 的主要与次要分析选择，最早以草案形式写于 2026-11-25 18:31 EST（项目文档 figure6_model_design_explained.md 第 15.1 节的版本记录），早于任务 6 汇报。
任务 6 汇报（提交 c86d7bd）中包含了按诊断组汇总的 T 层分布（全部 node × depth 合并：老年 CN 中 T > 2 为 4.5%，MCI 为 4.2%，AD 为 11.8%），这是在 R7 提交前看到的。该数值未校正年龄，不作为任何结论。
在 R7 提交之前，没有查看任何患者或非参考参与者的 Z 层结果、burden、组间差异或认知关联。
1. 修正 A2：患者与其他非参考参与者的打分带宽

全部 156 名老年 CN 拟合 Z 层模型时，内层交叉验证中 3 mm 与 5 mm 的 MLL 相差约 0.0001（平局），按机械规则选中 3 mm；而老年 CN 的 5 折 OOF 模型全部选中 5 mm。为保证组间比较中 CN 与患者用同样平滑程度的模型打分，为所有非参考参与者打分的 Z 层模型固定使用 5 mm；3 mm 版本作为敏感性分析。该修正在查看任何非参考参与者的 Z 层结果之前做出。

2. 偏离分数
Z 层： log(MD) ~ age + sex + thickness，按 node 中心化，截距不平滑，斜率和 log 方差用核平滑（M01u 型），predictive t 分布 z，不做方差偏差校正。
老年 CN：5 折 OOF 打分（每折带宽由内层 5 折交叉验证选择，结果均为 5 mm）。
其他所有参与者：用全部 156 名老年 CN 拟合的模型打分，带宽固定 5 mm（A2）。
3. 分析队列

所有参与者须满足现有的 QC 与覆盖率标准（覆盖率 ≥ 95%，配准 QC 通过，排除 D0271、D0285），且扫描时年龄在 50–78 岁（Z 层参考人群的年龄范围，不外推）。

组间比较队列 G： 156 名老年 CN（OOF）+ MCI + AD。
认知分析队列 C： G + 诊断为 Other/Impaired 和 Unknown 的参与者，且有 Global Cognition Composite。
在运行任何分析之前，先输出两个队列的人数表（按诊断组），并记录每一步排除的人数和原因。
4. 主要指标

全深度双侧 burden： 每名参与者有效 node × depth 中 |Z| > 2 的比例。

5. 主要检验（一个家族，Holm 校正，共 3 个 p 值）
P1a：MCI vs CN；P1b：AD vs CN（队列 G）。burden ~ 诊断组 + 年龄 + 性别 + 有效覆盖率，OLS，HC3 稳健标准误。报告校正后的组间差（百分点）及 95% CI。同时报告未校正的中位数差与参与者 bootstrap 95% CI，作为描述。
P2：认知关联（队列 C）。Global Cognition Composite ~ 标准化 burden + 年龄 + 性别 + 有效覆盖率，OLS，HC3。报告每 1 SD burden 对应的认知差异及 95% CI。
AD 组人数很少（约 6 人），P1b 无论是否显著，都只作为描述性证据解读。
6. 次要检验（不做多重比较校正，以置信区间解读）
外层正向 burden（深度 0–6，Z > 2）。使用与主要检验相同的模型。注明：选择这一指标的依据来自之前用旧模型做的探索性分析，以及 Fig 6 中外层年龄效应最强的结果。
7. 敏感性分析（只报告，不改变主要结论）
经验阈值（全深度下阈值 −1.986、上阈值 2.070，由老年 CN 的 OOF Z 估计）
认知模型加入诊断组作为协变量
认知分析只用 CN、MCI、AD（队列 G 中有认知分数者）
覆盖率 ≥ 98%
非参考参与者打分带宽 3 mm（A2 的对照）
截距平滑的 M01 型 Z 层
排除最外层 3 个深度点（0–2），检验 partial volume 的影响
加入 DWI 质量和头动指标作为协变量（数据可用后）
8. 对照模型（老师要求的 Fig 7B）

两个对照用与 Z 层完全相同的框架：老年 CN 作为参考、log 尺度（thickness 除外，用原始尺度）、5 折 OOF 打分、非参考参与者用全部 CN 拟合的模型打分、predictive t 分布 z、|Z| > 2 的 burden。

区域平均 MD： DK 68 个区域，每个区域取深度平均的 log MD；协变量为 age + sex + 区域平均 thickness；不做空间池化。
thickness： ico4 node 水平的 FreeSurfer thickness；协变量为 age + sex；空间池化与带宽选择方法与主模型相同（非参考参与者固定 5 mm）。

比较方式（次要，以置信区间解读）： 对三种偏离（column × depth、区域 MD、thickness），burden 均在老年 CN 中标准化。分别报告：P1a、P1b 的校正组间差（以 CN 标准差为单位），P2 的标准化 β，以及 AD vs CN、MCI vs CN 的 AUC。两两差值（column × depth 减对照）用参与者配对 bootstrap（10,000 次）估计 95% CI。

9. Fig 7A：个体偏离图示例的选择规则

在认知分析队列 C 中，按 Global Cognition Composite 取第 10、50、90 百分位最接近的各 1 名参与者，另加 AD 组中认知分数最低的 1 名，共 4 人。分数并列时取参与者 ID 排序最前者。另外展示偏离重叠图：每个 node × 深度带上，Z > 2 的参与者比例，按 CN、MCI、AD 分别展示。

10. 探索性分析（只报告估计值和置信区间，不报告 p 值，不做推断性结论）

各深度带 burden；局部脑龄差 ĝ；各认知领域的关联；整列偏离指标；负向 burden。

11. 报告方式

所有结果以估计值和 95% CI 为主；p 值只报告主要家族（附 Holm 校正后的值）。统计单位为参与者。

## Amendment A3 (2026-11-25): acquisition protocol and sex code

**时间与依据。** 本修正只基于参考人群（37 名年轻 CN、155 名老年 CN）的协议效应诊断（提交 5ab9c60），在查看任何 Fig 6C 汇总结果或 Fig 7 结果之前做出。

**协议。** 参与者中有 4 种 DWI 协议（`outputs/pre_fig7_checks/dwi_protocols.csv`）：P2（有效回波间隔 0.149 ms，读出时间 0.076 s，2022-07 至 2024-03）、P1（0.233 ms，0.119 s，2024-04 起），以及各 1 人的 P3、P4（0.266 ms，0.136 s）。在参考人群中，逐 node × depth 估计 log MD ~ 协议（P1 vs P2）+ sex + thickness（老年组另加 age）：
- 各深度带效应量的中位数都在 ±0.08 SD 以内；
- 最大约相当于 2 年的年龄效应（老年组外层）；
- 年轻组和老年组的方向不一致（外层分别为 −1.8% 和 +0.9%）；
- 逐位置离散度与抽样噪声相当；
- 两种协议下残差 SD 比的中位数接近 1。

另记录：年轻组中 P2 的 13 人年龄均为 45–49 岁（均值 46.9），P1 的 24 人为 28–49 岁（均值 43.0）。

**决定：** 主模型不变，不加协议。增加以下敏感性分析：
- (a) T 层和 Z 层模型加入协议协变量（二分类：P2 vs P1/P3/P4），其系数做空间池化；
- (b) R7 中 P1a、P1b、P2 的回归模型加入同一协议协变量；
- (c) 排除 D0029 和 D0267（P3、P4）。

**sex code。** 确认 SUBJECT_SEX 1 = 男、2 = 女：在 DICOM PatientSex 为 M 或 F 的 244 人中，与 DICOM 一致的为 241 人（98.8%）。D0230、D0180、D0236 三人不一致，均以元数据 SUBJECT_SEX 为准。增加敏感性分析：年轻参考组排除 D0236。


## R9 (2026-12-02): depth contrast (outer − inner) and boundary shift

Disclosure: Design proposed by the advisor after seeing Figure 6; bands, regions, shift size and models were fixed before any depth-contrast value was computed.

Source: `docs/depth_contrast_figure_instructions.md`, sections 1.1–1.7 verbatim below. Sections 1.8 (sensitivity) and 1.9 (relation to other tasks) are in the same file.

2026-12-02 先运行全皮层与线性插值的备选重采样（R9 1.4 的 fallback），结果标为暂定；精确重采样完成后以其为准，两者都报告。

### 1.1 Cohort
- **Primary:** all CN in the current Figure 6 model (M01u), **193 participants** = 37 young CN (28–49) + 156 older CN (50–78), from `cohort_table.csv` of task 0. This gives the widest age range.
- **Sensitivity (table only):** the 156 older CN (50–78), the age range of the Z layer and of Figure 7.
- The frozen 186-person Warped M2 cohort is not used (superseded).
- Use the same QC, coverage and MD processing as Figure 6 (Option 3 columns, 21 equidistant depth samples).
- Sex coding: 1 = male, 2 = female (verified). Age in decades (age / 10).
- All four model fits (2 models × 2 boundary conditions) and every region use **the same participants**. A participant missing any value needed by any fit is excluded from all fits, and the excluded participants are listed.

### 1.2 Depth convention and bands
- Columns are straight lines from the pial endpoint to the white endpoint (`03_column/build_template_columns.py`), sampled at fractions f = 0, 0.05, …, 1 (index k = 0…20; **0% = pial, 100% = white**). The spacing is equidistant, not equivolume.
- **Outer band:** 20–35% depth = indices 4, 5, 6, 7 (mean of the 4 samples).
- **Inner band:** 65–80% depth = indices 13, 14, 15, 16 (mean of the 4 samples).
- The two bands mirror each other around mid-depth and both stay at least 20% away from each boundary.
- **Depth contrast** C = mean MD(outer band) − mean MD(inner band), in raw MD units (×10⁻³ mm²/s). A positive age slope means MD rises faster with age in the outer band.
- **Ribbon-mean MD** R = mean of all 21 samples (0–100%).

### 1.3 Node mask and regions (fixed before results)
- Nodes: the 4,687 ico4 analysis nodes, minus the 170 without complete thickness in the 186 cohort, minus any node that fails the boundary-shift length check (1.4). The **same node mask** is used for both boundary conditions and both models.
- Regions: the **34 Desikan–Killiany cortical regions, combining both hemispheres** (each node's `template_label_name`), excluding unknown/medial wall. A region is analysed only if it has **≥ 5 valid nodes** after masking. The final list of regions and their node counts is written out and committed in step 1, before any outcome is computed.
- **Whole cortex:** all valid nodes. This is the **primary estimand**. The regional estimates are secondary.
- Aggregation: for each participant, compute C and R at every node, then average over nodes with equal node weight (ico4 nodes have approximately equal area). Thickness is the same node average of the local FreeSurfer thickness (`cortical_thickness` in the column files).

### 1.4 Boundary shift
- **Shift:** both boundaries move **0.25 mm toward the middle of the ribbon** (the pial boundary moves toward white matter, and the white boundary moves toward the pial surface). 0.25 mm is a quarter of the 1 mm voxel.
- In fractions: for participant i and node v, δ = 0.25 / L_iv, where L_iv is that participant's `column_length` at v. Each original fraction f maps to f′ = δ + f·(1 − 2δ). The bands (20–35%, 65–80%) and the ribbon mean are recomputed at the mapped fractions, so the band positions are now relative to the shifted boundaries.
- Length check: a node is dropped from the mask (for all analyses) if L_iv < 1.0 mm in any participant. The number of dropped nodes is reported.
- Thickness covariate: unchanged (original FreeSurfer thickness).
- Sampling at f′: **preferred** is exact resampling, i.e. build points pial·(1−f′) + white·f′, apply the existing T1→DWI transform, and sample MD trilinearly, exactly as in `04_profile_sampling/sample_template_columns.py`. **Fallback** (only if exact resampling is impractical; state which one was used): linear interpolation between the stored 21 samples along depth. Test for either route: at δ = 0 the code must reproduce the stored profiles (max relative difference < 1e-6).

### 1.5 Models (OLS, HC3 robust standard errors, 95% CI)
For the whole cortex and for each region separately:

- **Model A:** C ~ age_decade + sex + thickness
- **Model B:** C ~ age_decade + sex + thickness + R

Continuous covariates are mean-centred. Report β_age per decade with 95% CI. Fit both models under both boundary conditions (original, shifted), giving 4 fits per region.

### 1.6 Comparisons
- **Effect of adjusting for ribbon MD:** β_A − β_B, with a 95% CI from a participant bootstrap (10,000 resamples, fixed seed; refit both models in each resample).
- **Effect of the boundary shift:** Δβ = β_shifted − β_original for Model A and Model B separately, with the same participant bootstrap. Also report the change as a percentage of β_original.
- **Regional:** Benjamini–Hochberg FDR across regions within each model and boundary condition. The figure shows estimates and CIs. FDR is used only to mark regions, not to select them.
- **Interpretation (descriptive, fixed in advance):** the age association "persists after ribbon adjustment" if the whole-cortex Model B CI excludes 0 with the same sign as Model A. Boundary sensitivity is reported as Δβ and % change with CI; no pass/fail threshold.

### 1.7 Diagnostics to report (not used for decisions)
- Correlation between C and R, and the VIF of R in Model B (whole cortex and the regional range)
- Correlation between age and R
- Count of influential observations (Cook's distance > 4/n) for the whole-cortex fits; refit without them as a sensitivity line in the table only
- Number of nodes and participants per region

## V4-agebands (2026-12-02): M01u age-band check in older CN

Source: `docs/today_r9_core_and_v4.md` part 2. Written before any of these quantities was computed. Uses existing M01u outputs only (no normative refit), except that the young LOO log-MD residuals for B3 are not stored and are recomputed (leave-one-out refits of M01u at the fixed 5 mm T-layer bandwidth).

- 判断标准（在本次计算之前设定）：
  - Z 层在每个年龄段 × 深度带内，±2 覆盖率介于 93.5% 和 97.0% 之间，并且上、下尾各自介于 1.0% 和 4.0% 之间，即判为“该段已校准”。目标值为 95.45%，每侧尾部 2.275%。
  - 年轻组内的年龄斜率：如果任一深度带的平均斜率达到老年 CN 对应斜率的 50% 或以上，标记为“锚定存在偏差”，需要在文中讨论。

**B1 Z 层的年龄段校准**
- 使用 156 名老年 CN 的 Z 层 5 折 OOF 结果。
- 按年龄段（50–59、60–69、70–78）× 深度带（外 0–6、中 7–13、内 14–20），汇总所有被试和节点，报告：±2 覆盖率、上尾比例、下尾比例、每格的被试数。
- 另外报告每个年龄段的 Z 均值和标准差。

**B2 T 层的尺度**
- 使用老年 CN 的 T 值（相对 37 名年轻参照）。
- 在每个年龄段内，对每个节点 × 深度带，先减去该年龄段内的节点均值，再计算标准差，并在节点间汇总（中位数和四分位距）。
- 同时报告每个年龄段的 T 均值，按深度带分开（作为描述）。
- 理想的标准差接近 1。如果随年龄段明显增大，说明方差随年龄变化。

**B3 年轻参照组内的年龄斜率**
- 37 名年轻 CN（28–49 岁）：对每个节点，用 M01u 的 LOO log MD 残差（不含年龄项）对年龄回归，按深度带汇总平均斜率（每 10 年），并用被试 bootstrap（10,000 次）给出 CI。
- 老年 CN（156 人）：用同样的方法计算 T 对年龄的斜率，按深度带汇总，作为比较对象。
- 两者放在同一张表中，并给出比值（年轻组斜率 ÷ 老年组斜率）。

Implementation notes (fixed before computing):
- B1: Z from `outputs/task6/z_layer/z_M01u.npy`, rows with `z_scoring = older_cn_oof` (156); age bands by `age_at_scan` 50–59, 60–69, 70–78; coverage and tails pooled over participants × positions within each cell.
- B2: T from `outputs/task6/t_layer/target_t_M01u.npy` (older CN). SD computed per position (node × depth) within age band after removing the age-band position mean; median and IQR over the positions of each depth band.
- B3: per-position simple regression on age (with intercept); slopes per decade averaged over positions in the band; participant bootstrap 10,000 draws (seed 196) in each group. Comparator for the ratio and the 50% rule: older-CN log-MD residuals from the same M01u young-reference prediction (same units as the young residuals). The older-CN T-on-age slope is reported alongside, as specified.

## R9 amendment R9-A1 (2026-12-02): fixed-fraction band shift replaces the 0.25 mm boundary shift

Proposed before any depth-contrast value was computed. Trigger: the 1.0 mm length check of R9 1.4 dropped 629 nodes (13.9% of the mask, concentrated in thin cortex), against the requirement to use the same regions and participants. Supersedes R9 section 1.4 and the provisional-fallback line above. Full text (Chinese): `docs/depth_contrast_figure_instructions_zh.md`.

1. Shifted-band condition: outer 25–40% (indices 5–8), inner 60–75% (indices 12–15). R unchanged (all 21 samples).
2. No length check, no node dropped: all analyses use the 4,517-node mask (4,687 minus the 170 thickness-gap nodes). DK regions counted on this mask; regions with >= 5 nodes are analysed.
3. Stored samples used directly (no interpolation or resampling).
4. Δβ = β(shifted bands) − β(original bands), Models A and B separately, same bootstrap.
5. The "provisional (fallback interpolation)" label is dropped.
Figure: panel A shows the shifted bands instead of 0.25 mm dashed boundaries; panel D "β_shifted" means β with the shifted bands.

## V4-Z (2026-12-02): Z-layer candidate models (written before any computation)

任务原文（用户，2026-12-02）：

拟合三个候选：
Z0：现有模型，156 名老年 CN，log MD ~ 性别 + 厚度 + 年龄，方差恒定；
Z1：同 Z0，但 log 方差加入线性年龄项；
Z2：193 名 CN（28–78 岁），log MD ~ 性别 + 厚度 + 年龄的自然样条（df = 2），log 方差加入线性年龄项。
其余设定与 M01u 相同：节点内中心化、截距不平滑、斜率和 log 方差用 5 mm 测地线核池化、预测 t 分布。
用 5 折 OOF，各折按年龄段分层，所有候选使用相同的折。
在 156 名老年 CN 上比较三者的样本外 MLL（原始 MD 尺度，含 Jacobian），做被试配对 bootstrap 10,000 次。
按 V4-agebands 的标准，报告每个候选在 50–59、60–69、70–78 岁 × 外、中、内层的覆盖率和两侧尾部；Z2 额外报告 28–49 岁段（只作描述）。
选择规则（计算前写定）：如果候选相对 Z0 的 MLL 差值 CI 不含 0 且方向有利，并且达标格数不少于 Z0，就采用该候选；若 Z1 和 Z2 都满足，选 MLL 更好的那个；否则保留 Z0。
不改动 T 层、M01u 的其他输出，也不改动 Fig 7。

Implementation details (fixed before computing):
- Folds: one assignment for all 193 CN, seed 196, stratified by age band (28–49, 50–59, 60–69, 70–78), 5 folds. The older-CN test folds are identical for Z0, Z1, Z2. Z0/Z1 train on the older CN outside the test fold; Z2 trains on all 193 CN outside the test fold (young CN in other folds included). Young CN are scored only by Z2 (descriptive 28–49 cell).
- All candidates: fixed 5 mm kernel (no inner bandwidth selection), centred per-position OLS for the mean, local intercept, slopes pooled by kernel × 1/SE², variance correction "none" (as the existing Z layer), predictive t with df = n − p and leverage from the OLS Gram matrix.
- Age covariates: Z0/Z1 use (age − 60)/10. Z2 uses a natural cubic spline with df = 2 (basis x and one truncated-power term; knots at the minimum, median and maximum age of the 193 CN, fixed across folds), age in decades.
- Log-variance age term (Z1, Z2): two-stage. (1) OLS mean residuals r. (2) Per position, slope γ of log r² on centred (age/10); SE²(γ) = (π²/2)/Σ a_c². γ pooled with the 5 mm kernel by 1/SE². (3) Baseline variance at the training mean age s0² = Σ r² exp(−γ a_c)/(n − p), log s0² pooled exactly as the existing log variance (trigamma precision). Prediction σ²(age) = s0² exp(γ a_c), scale² = σ²(age)(1 + h). Z0 is the same code with γ = 0 and must reproduce task4.pool_with_weights.
- MLL: participant mean over positions of the original-MD log density (log-scale t density − log scale − log MD), over positions valid for all three candidates; paired participant bootstrap (10,000, seed 196) of the difference vs Z0; 95% percentile CI. "Favourable" = higher MLL.
- Calibration cells: V4-agebands criteria (coverage 93.5–97.0%, each tail 1.0–4.0%), 9 cells (3 age bands × outer 0–6 / middle 7–13 / inner 14–20).

## PCA-N (2026-12-02): normative models in PCA space (written before any computation)

任务原文（用户，2026-12-02）：

基：取 37 名年轻 CN 的 log MD 剖面，每个节点减去该节点的年轻组均值，所有节点合并估计一个 21×21 的 PCA 基，保留前 3 个成分。报告这 3 个成分保留的方差比例。对年轻人做留一法打分时，基排除当前被试后重新估计。
把所有人每个节点的剖面投影到基上，得到 3 个 PC 得分。
在 PC 得分上拟合候选模型。M01u 的版本：性别 + 局部厚度，节点内中心化，截距不平滑，斜率和 log 方差用 5 mm 池化，预测 t 分布。对照版本：不池化；正态而非 t 分布。
选择：比较年轻组留一法的 MLL（PC 得分空间，不需要 Jacobian），用被试配对 bootstrap 给出 CI；同时报告每个 PC 的 ±2 覆盖率和两侧尾部。
老年组：用年轻参照计算 PC 层面的 T；Z 版本沿用 V4-Z 中选定的方差设定。按 V4 的标准，分年龄段 × PC 报告校准。
同一节点 3 个 PC 残差之间的相关（年轻组），报告中位数和范围。
投影残差：每人每节点计算 ‖x − PPᵀx‖²。报告年轻组的分布、老年 CN 中残差与年龄的关系（斜率和 CI），以及残差在节点和深度上的分布。
不改动 M01u 的逐深度输出、R9 和 Fig 7。

Implementation details (fixed before computing):
- Profiles: log MD at the 4,687 nodes × 21 depths (same inputs as M01u); a node-profile with any invalid depth is missing. Basis: eigenvectors of the 21×21 covariance of young-mean-centred profiles pooled over all valid participant × node profiles (equal weight); top 3; sign fixed so each component's loadings sum to a positive value (if the sum is ~0, the largest-magnitude loading is positive). In LOO the node means and the basis both exclude the scored participant.
- PC scores: projection of the uncentred log-MD profile onto the basis (the centring is absorbed by the per-node intercept).
- Candidates (each PC modelled separately, centred per-node OLS on intercept + sex + local thickness): C1 = M01u-PCA (local intercept, slopes and log variance pooled with the 5 mm kernel, variance correction "none", predictive t df = n − p); C2 = C1 unpooled; C3 = C1 with a normal predictive (same location and scale, no t).
- Young LOO MLL: participant mean over valid node × PC log densities; paired participant bootstrap (10,000, seed 196) of C2 − C1 and C3 − C1. Decision rule: keep C1 unless a contrast has a higher MLL with the 95% CI excluding 0, in which case the higher-MLL candidate is preferred (descriptive; does not change M01u depth-wise outputs).
- Per-PC calibration (young LOO): ±2 coverage, upper and lower tails; z = predictive_z for t candidates, the standardised value for C3.
- Older CN: T = C1 fitted on all 37 young (basis from all 37); per age band × PC mean and SD reported (descriptive). Z = the V4-Z selected variance setting applied to PC scores (raw scale, no Jacobian), V4-Z folds and 5 mm pooling; calibration by age band (50–59, 60–69, 70–78) × PC with the V4-agebands criteria.
- Residual correlation: young LOO standardised residuals of C1; Pearson correlation across the 37 young per node for PC pairs (1,2), (1,3), (2,3); median and range over nodes.
- Projection residual ‖x − PPᵀx‖² with x the young-mean-centred log-MD profile (young: LOO mean and basis; others: all-37 mean and basis). Reported: young distribution of the participant mean over nodes; older CN participant mean regressed on age (per decade, OLS HC3, 95% CI); distribution over nodes (quantiles of the participant-mean map) and over depths (mean squared residual per depth).


## R10 (2026-12-02 evening): key validations (v3)

Source: `docs/key_validations_instructions_for_claude_code.md` (v3); tasks 1, 3, 4, 5, 7, 8 verbatim below. Task 2 is run by `spatial_scale_unified`; task 6 (V4) is complete (3b351b6).

Disclosure: “Step 1 第一轮（21 层，MAE）、第二轮（ΔR²，38 项 Holm）以及旧 Figure 5 的 ico3/4/5 结果，都是在本注册之前看过的。`spatial_scale_unified` 中 log MD 前七个尺度的结果，以及 R9 全皮层（f8dabda）、V4（3b351b6）和 PCA-N（1c31aa8）的结果，也在本注册之前看过。R10 的设计在计算任何新结果之前固定。Figure 6 和 Figure 7（Warped M2 版）的结果在模型选择之前已被查看。”

Note: task 1.2 "α 网格初始为 10⁻³–10³（13 个值）" is written verbatim; 10⁻³–10³ in half-decade steps gives 13 values.

### 任务 1　统一设定与队列核对（V11）

**1.1 队列核对**
- 列出 193 人（M01u、R9、V4、PCA-N）与 196 人（Step 1、旧 Fig 5、`spatial_scale_unified`）的差异：多出或缺少哪些 ID，以及各自的原因（覆盖率、协变量缺失、质控）。
- 建议统一为 193 人。如果差异来自合理的纳入规则，先报告，不要自行决定。

**1.2 统一配置文件**：写成 `validation_r10/unified_config.yaml`，后续任务都读取这个文件。
- MD 输入：log MD 为主分析，原始 MD 只作敏感性分析。
- 交叉验证：外层 5 折 × 20 次重复，内层 5 折选择 α。α 网格初始为 10⁻³–10³（13 个值）；如果最优值落在端点，向外扩展一个数量级，最多扩展两次。所有表征使用相同的折和种子。
- 协变量：性别、覆盖率，作为不惩罚项（通过残差化实现）。协议**不进**主分析（A3），加入协议的版本只作敏感性分析。
- 缺失值：在训练折内填补，方法与 Step 1 第二轮相同。
- 指标：年龄的样本外 ΔR² 为主，MAE 和 r 为辅。
- 推断：每个被试先对 20 次重复的 OOF 平方损失取平均，再做 10,000 次配对 bootstrap（固定种子），给出 percentile CI 和单侧尾概率 p。

**1.3 回归测试**：用统一配置重跑 Step 1 第二轮的区域均值、完整列和 PCA-3，报告与已有结果的差别，逐项说明原因。

**STOP 1**

### 任务 3　厚度与 column 增益（N1）

**3a**：导出 Step 1 第二轮厚度敏感性分析（全局厚度）的全部配对结果，包括相对区域均值和相对区域 profile。

**3b 局部厚度调整**（统一配置）：
- 列表征：在每个训练折内，把每个节点、每个深度的特征对该节点的局部厚度做回归，取残差；验证折使用训练折估计的系数。
- 区域表征：用区域平均厚度做同样的处理。
- 表征：区域均值、区域 profile、Schaefer 400 profile、列均值、完整列、PCA-3（PCA 在残差上估计）。
- 报告各表征相对区域均值、相对区域 profile 的配对差值，与未调整厚度的结果并列。

**3c**：
- 只用厚度：ico4 节点厚度，以及 DK 区域平均厚度。
- 厚度加 MD：ico4 节点厚度 + 列均值。
- 报告 ΔR²，以及“列均值 + 厚度”相对只用厚度的增量。

**事先写定的解释**：调整局部厚度后，如果列均值相对区域均值的增益（主分析为 +0.089）的 CI 下限仍大于 0，写“column 增益不能由局部厚度解释”；否则写“column 增益与局部厚度大部分重叠”。

### 任务 4　阴性结果的信息量（V8）

对下列比较，报告点估计、90% CI、最小可检测效应 MDE ≈ (z₀.₉₅ + z₀.₈₀) × bootstrap SE，以及这个 90% CI 能排除的最小等价界：
1. 列均值 − 区域 profile（主分析，以及调整全局厚度、局部厚度后）
2. PCA-3 − 区域 profile（同上三种情况）
3. R-contrast − 区域均值
4. ico5 − ico4、Schaefer 400 − ico4（取自 `spatial_scale_unified`）

这些都只作描述。

**STOP 2**

### 任务 5　部分容积正向模拟与 CSF（V2、V2b）　【最优先】

**依赖**：FAST 的 `pve_0/1/2` 已经生成并通过质控；被试的 DWI json 文件。

**5.0 采集参数**：从 json 读出采集矩阵、重建矩阵、FOV、层厚和层间距，按协议列出。说明 1 mm 是怎么来的：扫描仪零填充，还是图像域插值。

**5.1 正向模拟（V2）**：每个被试单独模拟，使用其真实几何。
1. 在 T1 网格上，用该被试的 FAST 部分容积图构造信号：S/S₀ = f_GM·exp(−b·D_GM) + f_WM·exp(−b·D_WM) + f_CSF·exp(−b·D_CSF)，b = 800。
   - 组织参数对所有被试固定，**不随年龄变化**：
     - D_GM：年轻组（37 人）全皮层中层（深度 8–12）log MD 均值的指数；
     - D_WM：年轻组白质 MD 的中位数；
     - D_CSF：年轻组脑室 MD 的中位数，或固定为 3.0×10⁻³ mm²/s，两种都报告。
2. 先降到实际采集分辨率（体素块平均），再按扫描仪的方式插值回 1 mm 网格。零填充用傅里叶零填充来近似。
3. MD_sim = −ln(S/S₀)/b。用现有的 bbregister 变换和 `sample_template_columns.py` 的采样方式（`order=1`），沿同一组 column 采样 21 层。
4. 在 MD_sim 上按 **R9 + 修正 A1** 计算：4,517 个节点；原始带为 20–35% 和 65–80%，移动后为 25–40% 和 60–75%；模型 A 和模型 B；193 人。得到全皮层和 DK 34 区的 β_age,sim。
5. **PC3 与投影残差**：把 MD_sim 投影到 PCA-N 的基上，计算老年 CN 中 PC1、PC2、PC3 的 T 均值随年龄段的变化，以及投影残差 ‖x − PPᵀx‖² 的年龄斜率，并与 PCA-N 的观测值并列。
- **测试**：令 f_CSF = f_WM = 0 时，β_age,sim 应为 0（容差 1e-8）。

**事先写定的解释**：
- 报告 β_obs / β_sim 及其 bootstrap CI。
- 如果 β_obs 的 CI 与 β_sim 的 CI 重叠，写“与部分容积可解释的幅度一致”，不声称是组织变化。
- 如果 β_obs 明显大于 β_sim，写“超过部分容积单独可解释的幅度”。
- PC3 和投影残差采用同样的写法：如果模拟能复现观测到的年龄趋势，就把它解释为部分容积的特征。

**5.2 CSF 协变量（V2b）**：
- 从 DWI 网格上的 CSF 比例图（**不乘脑掩膜**）采样，得到节点 × 深度的 CSF 比例，采样方式与 MD 相同。
- 在 R9 的模型 A 和模型 B 中，分别加入外层带和内层带的平均 CSF 比例，报告 β_age 的变化。
- 区域水平：各区域外减内对比的年龄斜率，与该区域外层 CSF 比例的年龄斜率之间的相关，并做 spin test。

**STOP 3**

### 任务 7　脑区内结构的可靠性（N2）

**数据**：156 名老年 CN。主分析用年龄斜率图：每个节点 × 深度带上，log MD 对年龄的斜率，调整性别和局部厚度。平均 T 图作为第二个版本。

**避免假的可重复性**：
- 年龄斜率版本不使用年轻参考组。
- T 版本把年轻参考组也随机分成两半，每一半老年人只用对应那一半年轻人作参考。

**步骤**（随机分半 1,000 次，固定种子）：
1. 每一半各自计算节点图，外、中、内三个深度带分别计算。
2. 每张图减去所在 DK 区域的均值，得到脑区内残差图。
3. 计算两半残差图之间的跨节点 Pearson 相关，报告中位数和 2.5–97.5% 分位数；同时按区域分别报告。
4. 噪声校正后的脑区内方差比例 = 两半残差图的协方差 ÷ 总方差。
5. 把残差图依次对节点的平均 sulc、curv、局部厚度和外层 CSF 比例（来自任务 5）做回归，取残差后重复第 3–4 步。
6. 用 Schaefer 400 的区域均值代替 DK 均值，重复第 2–4 步。
7. null：在其中一半里打乱年龄（T 版本中打乱被试标签），重复 1,000 次。

**事先写定的解释**：如果第 3 步中位数相关的 2.5% 分位数 > 0，并且高于 null 分布的 95% 分位数，写“脑区内结构可重复”。第 5、6 步只作描述。

### 任务 8　配准误差（V10）

1. 排除 bbregister 代价最高的 10% 被试，重跑两项：R9 模型 A（全皮层，原始带，4,517 个节点）；统一配置下列均值相对区域均值的比较。
2. 把所有采样点沿 column 方向整体平移 +0.5 mm 和 −0.5 mm（朝软膜为负），重新采样 MD，计算 R9 的外减内对比和模型 A 的 β_age。
- **测试**：平移量为 0 时，必须重现已存储的 profile（最大相对差 < 1e-6）。

**STOP 4**


---

## PRE-NM — 规范建模之前的关键验证（2026-12-03）

来源：`docs/pre_normative_validations_instructions.md`。任务 1–10 与报告格式按用户提供的原文逐字保留。任务 0 提交完成前，不启动本节的计算；每个 STOP 点报告并等待用户确认。

### 注册前已见结果的披露

“Step 1 第一轮（21 层，MAE）、第二轮（ΔR²，38 项 Holm）、全脑厚度调整敏感性分析、柱水平‘完整列 − 列均值’的探索性比较、`spatial_scale_unified`（196 人，含 ico3/ico4/ico5/完整 fsaverage 与原始 MD）、SS-E1 ico4 patch 平均，以及旧 Figure 5 的结果，均在本注册之前已被查看。ico4 最初是根据旧批次（原始 MD、单次划分）的 MAE 选定的。本节任务是在修正队列与配置后重新执行已预设的分析，以及新增的稳健性验证；新增部分的设计在计算前固定。”

补充披露：本节注册前还已查看 CN194 的 ico4 完整列 − 列均值探索性差值（主分析与全脑厚度调整）；CN194 空间尺度重跑已提交，PCA-3 − 列均值作业 374217/374222 也已提交。这些既有作业不是本 PRE-NM 统一配置下的计算。此前流程未将 D0343 的无效性别编码 9 作为缺失排除；相关含性别协变量结果需要按本节配置重新执行，不能作为本节确认性结果。

## 任务 1　队列与配置统一

### 1.1 队列定义

- **起点**：325 人。
- 排除 5 例经目视确认的 T1–DWI 配准失败（D0128、D0163、D0248、D0296、D0388），剩 320 人。
- 保留双侧覆盖率 ≥ 95% 的受试者（有效柱数 / 分析掩膜柱数），剩 313 人（含所有诊断）。
- 只保留认知正常者（CN）。
- 排除 D0271、D0285（源图像结构异常），得到 **194 名 CN**。
- **D0343 保留在队列中**，但其性别编码为 9（无效），实际性别正在核实：
  - 性别编码 9 **不得**作为性别值使用。
  - 在 D0343 的性别找回之前，凡是以性别为协变量的分析，暂时只在 193 人上运行（因协变量缺失而暂时排除 D0343），结果标注“D0343 待定”。
  - 代码要做到：一旦在人口学表中补上 D0343 的性别，就能直接在 194 人上重跑，不需要改代码。

### 1.2 排除规则的来源核实

报告以下内容：
- D0271、D0285 的“源图像结构异常”规则由谁、在什么时间、依据什么做出判断（例如对 T1 或 DWI 的目视质控）；该判断是否早于任何 MD 结果；
- 有无书面记录（文件路径、提交号）。

### 1.3 统一配置文件

写入 `validation_pre_nm/unified_config.yaml`，后续所有任务都读这个文件：
- **MD 输入**：主分析用 log MD；原始 MD 只作敏感性分析。
- **模型**：岭回归。
- **交叉验证**：外层 5 折 × 20 次重复，内层 5 折选 α。所有表征使用相同的折和种子；折按年龄分层。
- **α 网格**：10⁻³–10³，共 13 个值。若最优 α 落在端点，就往该方向扩展一个数量级，最多扩展两次。所有表征采用同一规则。
- **协变量**：性别、覆盖率，作为不惩罚项，通过训练折内残差化实现。**协议不进入主分析**；加入协议的版本只作敏感性分析。
- **预处理顺序**（全部在训练折内估计）：缺失值填补（与 Step 1 第二轮相同，写明方法）→ 协变量残差化 → 逐特征标准化 → （PCA 表征时）正交投影。PC 得分不再逐成分标准化。
- **主指标**：年龄的样本外 ΔR²，即“协变量 + 表征”模型相对“仅协变量”模型增加的 R²。辅助指标为 MAE 和 Pearson r。
- **推断**：每名受试者先对 20 次重复的 OOF 平方损失取平均，再按受试者配对做 bootstrap（10,000 次，固定种子）。报告 percentile 95% CI，以及单侧尾概率 p = (1 + #{bootstrap 差值 ≤ m}) / 10001。优效检验取 m = 0，非劣效检验取 m = −0.01。

### 1.4 采集分辨率核实

1. 查找原始 DICOM（或 GE 原始数据）是否可以访问。
2. 如果可以，按协议各取 1–2 名受试者，读取以下字段并按协议列表报告：
   - (0018,1310) Acquisition Matrix
   - (0028,0030) Pixel Spacing
   - (0018,0050) Slice Thickness
   - (0018,0088) Spacing Between Slices
   - (0018,1100) Reconstruction Diameter
   - GE 私有标签中与重建矩阵、零填充、部分傅里叶相关的字段
3. 结论只回答一个问题：名义 1 mm 面内分辨率是原生采集得到的，还是重建插值（例如 328 → 512）得到的。
4. 如果无法访问原始头信息，报告“无法确定”，不要推测。

### 1.5 重复扫描清单

列出同一受试者有两次及以上可用 DWI 的情况，包括 ID、扫描间隔、诊断、协议和是否通过质控，用于判断能否做重测信度分析。

**STOP 1**：报告 1.1–1.5。

---

## 任务 2　读出时间抽查

**背景**：P1 与 P2 的回波间距（233 µs）和扫描仪软件相同，只有 dcm2niix 版本不同（P1：2024-02；P2：2023/2021），因此推导出的总读出时间不同（P1：0.119 s；P2：0.076 s，比值为 512/328），并被传入了 `dwifslpreproc`。本任务检验这一差异对最终 MD 剖面的影响。

**方法**
1. 从 P2 的认知正常者中，按年龄三分位分层，各抽 1–2 人，共 5 人（固定种子）。
2. 对这 5 人，读出时间改用 P1 的约定（0.119 s），其余预处理完全不变（去噪、topup/eddy、掩膜、偏置场校正、张量拟合），重新得到 MD。
3. 用现有的 bbregister 变换和 Option 3 柱坐标，重新采样 21 层剖面（三线性插值，`order=1`）。
4. 输出写入新目录，不覆盖现有输出。

**报告**：对每名受试者、每个深度：
- 新旧 MD 差值的中位数、第 95 百分位绝对值和最大绝对值；
- 新旧剖面在节点间的 Pearson 相关；
- 中位绝对差值占该深度被试间标准差（在 194 名 CN 中计算）的比例。

**判定标准（预设）**
- 每个深度的“中位绝对差 / 被试间 SD” < 0.05，并且新旧剖面的节点间相关 ≥ 0.99：判为差异可以忽略，在方法部分说明即可。
- 否则判为差异不可忽略，报告后等待确认，再决定是否重新处理全部 P2。

另外，请查阅相应 dcm2niix 版本的发布说明，说明两个版本对 GE 数据读出时间的计算方式有何不同，并判断哪一个与实际采集一致。如果无法确定，就写“无法确定”。

---

## 任务 3　在统一配置下重新执行表征比较与采样密度比较

**说明**：这是在修正队列和配置之后，对已经预设的分析重新执行。比较族和解释规则保持原样。

### 3.1 2 × 2 表征比较及 PCA（年龄）

表征定义如下（全部为 log MD）：

| 表征 | 定义 |
|---|---|
| 区域均值 | DK 68 区，对完整 fsaverage 分辨率下有效顶点的 log MD 取区域平均，再对 21 层取平均 |
| 区域 profile | DK 68 区，同上，但保留 21 层 |
| 列均值 | ico4 4,687 个节点的点采样，对 21 层取平均 |
| 完整列 | ico4 4,687 个节点 × 21 层 |
| PCA-k（k = 1–4，以及全部成分） | 完整列在训练折内做正交 PCA 投影 |
| R-contrast | 外层 20–35%（深度索引 4–7）平均 log MD 减去内层 65–80%（索引 13–16）平均 log MD。计算水平（节点或区域）与 Step 1 第二轮的实现相同，并写明是哪一种 |

- **分析版本**：(a) 主分析；(b) 全脑平均厚度作为不惩罚协变量的厚度敏感性分析。
- **比较族**：沿用原先预设的 38 项 Holm 校正，即 2（主分析、厚度敏感性）×［8 项相对区域均值的优效比较 + 7 项相对区域 profile 的优效比较 + 4 项 PCA 相对完整列的非劣效比较］。未达到方差门槛的 PCA-k，在家族中输入 p = 1。
- **方差门槛**：训练折内保留方差 ≥ 95%。
- **恒等性测试**：PCA-全部成分与完整列的岭回归预测必须一致（误差 < 1e-10）。

**探索性比较**（不纳入比较族，只报告配对差值和 95% CI；主分析与厚度敏感性分析各做一次）：
- 完整列 − 列均值
- PCA-3 − 列均值

### 3.2 点采样密度序列（年龄）

- **表征**：ico3、ico4、ico5、完整 fsaverage 的点采样完整 21 层，log MD 为主，原始 MD 作敏感性分析。
- **比较族**：沿用原先预设的 32 项 Holm 校正。
- **等价检验**：ico5 − ico4、完整 fsaverage − ico4 的 90% CI 完全落在 ±0.01 内，才判为等价。

### 3.3 补充材料：其他顶点选取方式（不进入主线）

- DK、Schaefer 100、200、400 的区域 profile（对完整 fsaverage 顶点的 log MD 取区域平均，保留 21 层）。
- ico4 patch 平均：对 fsaverage 白质面上的测地 Voronoi patch 取区域平均，划分方式与 `exploratory_ico4_patch` 中所用的相同。
- 报告它们相对 ico4 点采样完整列的配对差值和 95% CI，只作描述。

**输出**：对每个表征，报告 ΔR²［95% CI］、MAE 和 r；对每项比较，报告配对差值［95% CI］、原始单侧 p 和 Holm p（如适用）；报告最优 α 是否落在网格端点。

**STOP 2**：报告任务 2 和任务 3 的结果，并与 196 人版本逐项对比，说明每处差异的来源。

---

## 任务 4　局部厚度调整（空间线）

**目的**：检验柱水平的空间信息增益在去除局部皮层厚度后还剩多少。

**方法**（统一配置；log MD）
- **柱表征**：在每个训练折内，把每个节点的每个深度特征对该受试者在该节点的局部 FreeSurfer 厚度做线性回归，取残差；验证折使用训练折估计出的系数。
- **区域表征**：用该受试者的区域平均厚度做同样的处理。
- **涉及的表征**：区域均值、区域 profile、列均值、完整列、PCA-3（PCA 在残差上估计）。
- **比较**：相对区域均值的配对差值；相对区域 profile 的配对差值；探索性比较“完整列 − 列均值”和“PCA-3 − 列均值”。
- **单用厚度的参照**：
  - 只用厚度作特征的模型：ico4 节点厚度图；DK 区域平均厚度。
  - “列均值 + ico4 节点厚度”相对“只用 ico4 节点厚度”的增量。

**判定标准（预设）**
- 调整局部厚度后，列均值相对区域均值的配对差值，其 95% CI 下限 > 0：写作“柱水平的空间增益不能由局部厚度解释”。
- 否则写作“柱水平的空间增益与局部厚度大部分重叠”。
- 深度增量（完整列 − 列均值）只作描述：报告调整前后的点估计和 CI，并说明是否减少。

---

## 任务 5　阴性与“无差异”结果的信息量

对下列每个比较，报告：
- 点估计、95% CI、90% CI；
- 按 bootstrap SE 计算的最小可检测效应：MDE ≈ (z₀.₉₅ + z₀.₈₀) × SE，单侧，80% 功效；
- 这个 90% CI 能排除的最小等价界（即 max(|下限|, |上限|)）。

比较列表：
1. 列均值 − 区域 profile（主分析；全脑厚度；局部厚度）
2. 完整列 − 区域 profile（同上）
3. PCA-3 − 区域 profile（同上）
4. 区域 profile − 区域均值（同上）
5. 完整列 − 列均值、PCA-3 − 列均值（同上）
6. R-contrast − 区域均值
7. ico5 − ico4、完整 fsaverage − ico4（log MD 与原始 MD）

本任务只作描述，不改变任何预设判定。

**STOP 3**：报告任务 4 和任务 5 的结果。

---

## 任务 6　配准误差敏感性

### 6.1 排除配准代价较高者

- 在 194 名 CN 中，排除 bbregister 代价最高的 10%，重跑以下分析（统一配置）：
  - 列均值相对区域均值；完整列 − 列均值；
  - 深度对比的年龄回归：C = 外层 20–35% 平均原始 MD − 内层 65–80% 平均原始 MD，先在 ico4 节点上计算，再等权平均到全皮层（4,687 个节点中去掉 170 个厚度不完整的节点，共 4,517 个）。模型 A：C ~ 年龄/10 + 性别 + 厚度；模型 B：模型 A 加入全层平均 MD（21 层的平均）。OLS，HC3 稳健标准误。
- 与不排除时的结果并列报告。

### 6.2 沿柱方向整体平移

- 对每名受试者、每个节点，把 21 个采样点沿柱方向（从软膜指向白质的单位向量）整体平移 +0.5 mm 和 −0.5 mm（负号表示朝软膜方向）。
- 在原始 MD 图上重新采样：使用现有的 T1→DWI 变换和三线性插值，方法与 `04_profile_sampling/sample_template_columns.py` 相同。输出写入新目录。
- **测试**：平移量为 0 时，必须重现已存储的剖面（最大相对差 < 1e-6）。
- **报告**：
  - 平移前后各深度剖面的节点间相关；
  - 6.1 中模型 A 和模型 B 的 β_age 在平移前后的变化；
  - 列均值相对区域均值的 ΔR² 变化（统一配置）。

**判定**：只作描述，报告变化量和百分比，不设阈值。

---

## 任务 7　Figure 2 一致性数值报告（只读已有结果，不重新计算）

对 `max_available` 和 `common_cohort` 两个版本，报告：
- O2-Column 与 O3、O2-FS 与 O3 的逐深度剖面相关和 MAE（受试者中位数、IQR、受试者 bootstrap 95% CI）；
- 一致性与曲率的受试者水平 Spearman 相关，以及 Wilcoxon 检验结果；
- 两个比较的人数；
- 另外报告 O2-FS 的 ico4 年龄预测基线（`figure5` 中的 Option 2-FS 基线），并说明它与 O3 的比较是否在相同设定下进行。若不是，就在统一配置下重跑 O2-FS 的 ico4 完整列，并与 O3 的 ico4 完整列做配对比较。

---

## 任务 8　Figure 4 数值报告（只读已有结果）

报告 313 人主分析的以下结果：
- 4B：0–10 mm 局部超额相似性的 AUC，以及受试者 bootstrap 95% CI；
- 4C：λ 的中位数、IQR，以及分半信度；
- 4D：Δ_D = D_跨区域 − D_区域内 的距离曲线（各距离分箱的中位数和 IQR）、0–10 mm 汇总值，以及受试者 bootstrap 95% CI；
- Figure 4 队列的诊断构成；
- ico4 相邻节点之间测地距离的中位数和 IQR（在 fsaverage 白质面上计算），用于与 λ 对照。

---

## 任务 9　Figure 3 厚度数值核对（只读）

Figure 3 中，厚度对 MD 的偏 R² 在正文和表格中不一致（4.4% / 归一化深度 0.45，与 4.2% / 0.50）。请找出两组数值各自的来源（脚本、队列、深度定义），说明哪一组是正确的，以及差异的原因。

---

## 任务 9b　Figure 5 曲率分析的报告（只读）

Figure 5 中曾检验过加入曲率后的年龄预测，结果显示 MAE 变差。请报告这项分析的具体设定：
- 曲率的加入方式：作为特征还是作为协变量；用的是哪种曲率（curv 还是 sulc），以及是局部值还是全局值；
- 队列、MD 尺度和交叉验证方式；
- 结果：MAE 及其 CI。

本任务只报告已有结果，供补充材料使用，不改变本文件中的任何设定。

---

## 任务 10　重测信度（有条件执行）

只有在任务 1.5 找到足够的重复扫描时才执行，人数阈值在 STOP 1 之后确认：
- 对列均值、完整列、PCA-3 得分和区域均值，计算节点或区域水平的组内相关系数 ICC(2,1)，按深度带报告中位数和 IQR；
- 报告两次扫描之间剖面的节点间相关。

**STOP 4**：报告任务 6–10 的结果。

---

## 报告格式（所有 STOP 点）

- 开头先写 3–5 行摘要，指出哪些预设判定成立、哪些不成立。
- 每个表格都写明人数、配置哈希、输出路径。
- 与预设判定不一致的地方，单独列出。
- 涉及 D0343 的分析，注明是在 193 人还是 194 人上运行的。

### PRE-NM 修订 A1（2026-12-03，用户在 STOP 1 明确确认；恢复原预设）

1. 访视匹配沿用原 Figure 5 的规则：影像队列194人，性别完整队列193人（D0343待定）。无效性别9不得作为数值协变量。
2. **恢复原预设**：任务3.1严格沿用原38项比较及Step1原来的单侧percentile尾概率。任务3.2严格沿用原32项族，保留DK/Schaefer及全部原尺度，差异比较保持原来的双侧检验；原族中的ico5相对ico4等价检验保留。新说明所引出的“20项、单侧”解释作废。新增完整fsaverage相对ico4的TOST放在比较族外，只作描述，不改变原32项校正。
3. 任务10取消：未找到独立重复扫描。
4. D0271、D0285继续从主分析排除。新增加回两例的敏感性分析：影像196人，当前性别完整195人（D0343待定）；重跑任务3.1关键比较及R9全皮层模型A/B。其余配置与主分析一致，不以敏感性结果改变主分析排除决定。
5. 授权继续任务2、任务3，到STOP2报告并等待确认；任务4–9b仍受后续STOP门控。

实施细节：任务3.1 R-contrast仍为ico4节点水平（4687个），只使用索引4–7减13–16；其他表征为完整21层。新增加回敏感性中运行任务3.1全部表征以覆盖关键比较，但其p值不混入主分析原38项家族。每个训练/验证过程使用当前队列的年龄分层折并重新拟合。


### PRE-NM 修订 A2（2026-12-03，任务2 SD分母澄清，用户确认）

任务2按194人计算每个ico4节点×深度的被试间SD（样本SD，ddof=1），再取每个深度跨节点SD的中位数作分母；分子为该深度节点间新旧MD绝对差的中位数。预设判据仍为每个深度比值<0.05且节点间Pearson相关≥0.99，所有5人×21深度均须通过。年龄三分位按2、1、2人抽取，seed=20261202；只检验本批5人，不自动触发全部P2重处理。
