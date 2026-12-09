# CSF PVE 与 MD 掩膜边界检查

327 人处理名单；边界检查完成 327/327，FAST 完成 327/327。QC 未通过者保留并标记。没有进行 CSF 深度采样。

汇总时间：2026-12-02T16:56:11-05:00。计数为本次汇总的快照；批处理结束后由收集任务自动更新。

## 数据与处理

FAST 固定使用 `/home/apps/fsl/6.0.7.6/bin/fast -t 1 -n 3`，避开默认命令中指向旧安装目录的包装脚本。输入为 FreeSurfer `nu.mgz` 乘以 `brainmask.mgz>0`，不套用 DWI 掩膜。PVE 保持 T1 体积的图像几何，pve_0 对应 T1 低信号的 CSF 类，并检查三类强度顺序、概率范围及概率和。

MD 与 DWI 掩膜要求相同体素网格和 affine；内外边界各为六邻接一体素层。深度审计使用 full-fsaverage 全分析节点，不限于 ico4。profile 为 pial→white，索引 0 最外层，索引 20 最内层；同时报告最外 0–20% 深度。保留清洗前后结果，主计数不先按 column_valid 过滤，另报告保留列子集，避免清洗掩盖原始失败。

## 体素边界 MD

| region | n | n_nonfinite | n_zero | n_negative |
| --- | --- | --- | --- | --- |
| inner_boundary_6conn | 20537169 | 2335223 | 0 | 4611934 |
| inside_brain | 514924521 | 2387454 | 0 | 15868271 |
| outer_boundary_6conn | 18872911 | 0 | 18872911 | 0 |

掩膜外 0 可为计算或掩膜填充值，不能解释为真实低扩散。非有限值与负值分别报告；没有修改或重新清洗原始 MD。

外边界全为 0 的受试者为 327/327；这是支持范围/填充值现象，不能视为有效组织 MD。

## 最外层与插值支持

深度 profile 可检查 325/327 人。缺失 profile 的受试者仍保留体素边界和 FAST 结果。

| issue | subjects_with_issue | total_outer_samples |
| --- | --- | --- |
| raw_n_zero | 294 | 128533 |
| raw_n_nonfinite | 131 | 517194 |
| raw_n_negative | 325 | 178266 |
| clean_n_nonfinite | 325 | 1588886 |
| retained_clean_n_zero | 0 | 0 |
| retained_clean_n_nonfinite | 0 | 0 |
| retained_clean_n_negative | 0 | 0 |
| n_mixed_mask_interpolation_stencil | 314 | 305542 |
| n_nearest_outside_dwi_mask | 309 | 228760 |

mask 插值占有率介于 0 和 1 表示三线性采样模板跨越 DWI 掩膜边界，即使最近体素在掩膜内，也可能混入掩膜外填充值。上述 stencil 计数基于全部 analysis-mask 和 mapping-valid 列，不等同于清洗后保留列的冲突数。清洗后完整 profile 为 NaN 可能是整列排除，不应一律当作原始 MD 缺失。

清洗后保留列最外层：0 值 0 个，非有限值 0 个，负值 0 个。有效值检查不能证明没有 CSF 部分容积效应，也不能证明插值模板全部位于 DWI 掩膜内。

### QC 分层的最外层原始值检查

| population | subjects | profiles_available | subjects_raw_zero | subjects_raw_nonfinite | subjects_raw_negative | subjects_mixed_mask_stencil |
| --- | --- | --- | --- | --- | --- | --- |
| all327 | 327 | 325 | 294 | 131 | 325 | 314 |
| coverage313 | 313 | 313 | 285 | 124 | 313 | 305 |
| CN196 | 196 | 196 | 180 | 86 | 196 | 191 |

## FAST 输出

完成 327/327 人，数值 QC 通过 327/327。每人 CSF 文件路径见 `fast_pve_quality.csv` 与 `subject_status_327.csv`。

## 后续采样的限制

边界检查先于任何 CSF 深度采样。本次仅生成 T1 空间 PVE 和审计 MD 支持范围，没有将 CSF 重采样到 DWI，也没有沿 cortical column 取 CSF 值。T1 脑提取支持范围外的 PVE 为结构性零，不能据此判断真实 CSF 缺如。实际 CSF 与 DWI 掩膜的空间冲突还需正确配准后核对；MD 边界风险本身不是组织分类证据。

全部逐深度计数、QC 分层标记、输入 SHA256、FAST 命令与计算节点记录均保存在 `outputs/`。
