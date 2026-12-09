# PRE-NM — STOP 1 报告（2026-12-03）

任务 0 已先提交：`f96fcaf`；本轮仅完成任务 1，未启动 PRE-NM 任务 2–10。
影像队列为 194 人；D0343 性别待定，含性别协变量分析暂为 193 人。编码 9 已作为缺失处理，未推断或补录。
CN194 的筛选链需要补写原 Figure5 的访视匹配规则：313 人中有 231 名严格 CN，额外 35 人因原访视规则不纳入 CN196。
可访问目录未取得原始 DICOM/GE 头，名义 1 mm 是否原生采集：无法确定。356 个 DWI 文件副本去重后为 346 名被试各一套 series，未找到可用于重测的独立重复扫描。

## 1.1 队列与 D0343

配置 SHA256：`42f6d46a459096844a8740e9a7d5d054cb471dff493a7908148164c8192bc1ec`。
输出：`task1/cohort_flow.csv`、`cohort_imaging_194.csv`、`cohort_sex_complete.csv`、`demographics.csv`。

| 筛选步骤 | 人数 |
| --- | ---: |
| 完整 Option3 | 325 |
| 目视配准通过（排除指定5人） | 320 |
| 双侧覆盖率 ≥95% | 313 |
| 匹配访视严格 CN（尚未套用访视匹配规则） | 231 |
| 沿用 Figure5 主分析访视匹配规则 | 196 |
| 排除 D0271、D0285 | 194 |
| 性别协变量完整（D0343 待定） | 193 |

325→320 的差集已逐 ID 核实为 D0128、D0163、D0248、D0296、D0388。CN196 与原始统一分析名单一致；再排除两例得到 194。35 名 CN 的访视规则排除明细见 `strict_CN_excluded_by_visit_rules.csv`。本轮未自行把这 35 人纳入。
`cohort_config.py` 每次读取 `demographics.csv`，只接受 sex_code 1/2。将经正式确认的 D0343 性别补入该表后，会自动由 193 人恢复到 194 人；无需改代码。D0343 的原始表值仍为 9。DWI JSON 的 PatientSex 和 BXH 的 sex 均为 M，但这只是候选核实线索，不等于已获授权的人口学更正。此前 CN194 模型直接使用了编码 9，因此只能作为配置修订前已见结果，不能当作本 PRE-NM 的有效统一配置结果。

## 1.2 源图像排除规则的来源

配置 SHA256：`42f6d46a459096844a8740e9a7d5d054cb471dff493a7908148164c8192bc1ec`。
人数：2 例排除，194 人影像队列；输出 `source_image_exclusion_provenance.csv`。

| ID | 已有依据 | 阅片者、准确时间 | 是否早于任何 MD 结果 |
| --- | --- | --- | --- |
| D0271 | native T1 和 raw DWI 的左后内侧 CSF 样结构改变；局部皮层柱不代表完整正常皮层带 | 可核实的签名阅片者及决定时刻未记录 | 否：区域 MD/z 极端分布首先触发了源影像复核 |
| D0285 | 人工复核表：confirmed structural missing tissue | 可核实的签名阅片者及决定时刻未记录 | 现有记录无法确认 |

书面证据：`analysis_results/supplement_figure6/qc/D0271/REPORT.md`；`analysis_results/supplement_figure6/qc/manual_source_image_review/review_checklist.csv`；`analysis_results/supplement_figure6/scripts/prepare_source_image_review_queue.py`。已验证提交 `13caf6a`（2026-11-25，作者 Xintong Xu）中的 review_queue 脚本明确列出两例已确认排除。提交作者不能直接等同于阅片者，提交日期不能等同于判定时间；QC REPORT 本身位于结果文件系统，未在该提交中跟踪。不能把这项排除包装成查看任何 MD 之前的盲 QC。

## 1.3 统一配置与可执行性

配置 SHA256：`42f6d46a459096844a8740e9a7d5d054cb471dff493a7908148164c8192bc1ec`。
人数：影像 N=194，当前性别协变量 N=193（D0343 待定）；配置文件 `../unified_config.yaml`。

主分析 natural log MD；原始 MD 仅敏感性；Ridge；外层年龄分层5折×20次、内层年龄分层5折；主分析不惩罚协变量为截距、性别、覆盖率，不含协议；协议和全脑厚度分别为敏感性版本。初始13点 α 网格为 10^-3–10^3，只根据内层验证误差按端点方向每次扩一个数量级，最多两次；不得用外层结果决定扩展。
缺失处理与 Step1 第二轮一致：训练折逐特征算术均值填补，全缺失训练特征填0。然后训练折残差化、总体 SD 标准化、可选正交深度 PCA；PC 得分不再标准化。与旧结果不同，这次必须重新生成年龄分层折，不能继续沿用此前未分层的 CN194 KFold。
每人先平均20次 OOF 损失，再做被试配对 bootstrap 10,000次，seed=20261202；percentile 95% CI，按原文给定单侧 bootstrap 尾概率；优效边界0、PCA非劣效边界−0.01。任务3.1 固定38项族。两项性别门控测试通过。

## 1.4 原始采集分辨率核查

配置 SHA256：`42f6d46a459096844a8740e9a7d5d054cb471dff493a7908148164c8192bc1ec`。
检索范围覆盖现有转换后 346 名被试，不是最终分析人数；协议代理示例 N=6；输出 `raw_search_scope.csv`、`raw_header_candidates.csv`、`protocol_converted_header_proxies.csv`。

已检索：`/mnt/newStor/paros/paros_WORK/tmp_ADRC_MUSE`（7596个文件）；`xintong/data/ADRC_raw_data`（1598个文件）；`ADRC_inputs`（空）；`QIAL_DB/azurefiles/nifti`（1130个文件）。原始头候选0；这些目录主要为 NIfTI、JSON、BXH 和处理产物，不等于 DICOM/GE 原始数据。不能保证其他未连接存储也不存在原始数据。

| 协议 | 转换后代理示例 | Acquisition Matrix（JSON） | AcquisitionMatrixPE / ReconMatrixPE | SliceThickness / SpacingBetweenSlices | 原始 PixelSpacing / ReconstructionDiameter / GE 私有标签 |
| --- | --- | --- | --- | --- | --- |
| P1 | D0057、D0060 | 164 328 | 328 / 512 | 1 / 1 mm | 未取得 |
| P2 | D0007、D0049 | 164 328 | 328 / 512 | 1 / 1 mm | 未取得 |
| P3 | D0029（此协议仅一例可匹配示例） | 164 328 | 328 / 512 | 1 / 1 mm | 未取得 |
| P4 | D0267（此协议仅一例可匹配示例） | 164 328 | 328 / 512 | 1 / 1 mm | 未取得 |

上表是转换后字段，不冒充原始 DICOM 标签。原始 (0018,1310)、(0028,0030)、(0018,0050)、(0018,0088)、(0018,1100) 以及 GE 重建/零填充/部分傅里叶私有标签均未能直接核对。**名义1 mm面内分辨率来自原生采集还是重建插值：无法确定。**

## 1.5 重复扫描清单

配置 SHA256：`42f6d46a459096844a8740e9a7d5d054cb471dff493a7908148164c8192bc1ec`。
检索文件副本 N=356，按 subject ID + SeriesInstanceUID 去重后 N=346套，对应346名被试；有至少两套独立 DWI series 的被试 N=0。输出：`dwi_file_inventory.csv`、`dwi_unique_scan_inventory.csv`、`repeat_scan_inventory.csv`（仅表头，无符合条件行）。

同一 series 在 ADRC_raw_data 与 tmp_ADRC_MUSE 中的拷贝只算一次；reverse-phase b0不算另一套DWI；临床多次访视不算重复影像。未找到独立重复扫描，故扫描间隔、第二次扫描诊断/协议/QC 无可报告值。尚不能开展任务10重测信度；需要另行提供未纳入当前目录的重复DWI或确认没有可用数据。

## 与原文需澄清之处（STOP 1）

1. **队列流程缺少访视匹配筛选。** 如严格仅按“313→所有CN→排除2人”，得到229人，不是194。建议明确保留 Figure5 原有访视规则，使用当前194影像/193性别完整队列。
2. **任务3.2的32项族与新范围不一致。** 原32项为 2输入×2协变量版本×（7个非ico4尺度差异+1个ico5等价），其中含DK/Schaefer；原差异检验为双侧。新说明把DK/Schaefer移到描述性补充，同时新增完整fsaverage等价，并要求原始单侧p。若只按4个点采样尺度、2输入、2协变量版本，3个差异+2个等价合计20项，并非32项。配置保留“原文32项”但成员标记待确认，未擅自改成20，也未启动检验。
3. **任务8“只读已有结果”与“计算ico4节点测地距离”可能冲突。** 后续先查已保存的测地距离；若只有欧氏/近邻距离，则报告缺项并在新增计算前确认。
4. **排除规则不能声称在任何MD结果之前盲定，阅片者及准确时点仍缺证据。** 需要用户补充来源记录才可进一步完善。

已停在 STOP 1。依据 `docs/pre_normative_validations_instructions.md` 中“每个 STOP 点停下，报告后等待确认”及任务1的“STOP 1：报告1.1–1.5”，本轮不继续任务2–10。
