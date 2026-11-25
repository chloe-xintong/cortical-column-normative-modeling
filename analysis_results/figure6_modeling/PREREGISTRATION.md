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
