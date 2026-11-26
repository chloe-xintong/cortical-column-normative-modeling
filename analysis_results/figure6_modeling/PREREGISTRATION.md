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
