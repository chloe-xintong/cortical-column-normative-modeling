# dcm2niix GE 读出时间：版本核查

核查对象为官方标签 v1.0.20210317、v1.0.20230411、v1.0.20240202。保存的逐版本源码、GE文档及SHA256见同目录 `sources.json`。此核查不修改任何原始侧车或生产结果。

- [2021 发布说明](https://github.com/rordenlab/dcm2niix/releases/tag/v1.0.20210317)、[2023 发布说明](https://github.com/rordenlab/dcm2niix/releases/tag/v1.0.20230411)、[2024 发布说明](https://github.com/rordenlab/dcm2niix/releases/tag/v1.0.20240202)均未直接列出足以复原本例GE读出时间差异的完整算术，因此还核对了对应标签的转换源码。
- [2021源码](https://github.com/rordenlab/dcm2niix/blob/v1.0.20210317/console/nii_dicom_batch.cpp#L1573)与[2023源码](https://github.com/rordenlab/dcm2niix/blob/v1.0.20230411/console/nii_dicom_batch.cpp#L1999)的GE分支先依采集PE行数、ASSET及Fourier相关取整规则形成中间读出时间，再除以 `ReconMatrixPE−1` 得到有效回波间距；最终乘回 `ReconMatrixPE−1` 输出总读出时间。
- [2024源码](https://github.com/rordenlab/dcm2niix/blob/v1.0.20240202/console/nii_dicom_batch.cpp#L2123)与[同期GE说明](https://github.com/rordenlab/dcm2niix/blob/v1.0.20240202/GE/README.md#total-readout-time)改用 `PE_AcquisitionMatrix−1` 归一化该中间读出时间，然后乘 `ReconMatrixPE−1` 生成最终总读出时间。

在不加速、无需额外取整且输入为233 µs、328采集PE行、512重建PE行的代数示例中，旧分支得到 `233e-6 × 327 = 0.076191 s`；2024分支得到 `233e-6 × 511 = 0.119063 s`。这些与本项目P2、P1的保存字段吻合。精确比值是511/327；任务背景中的512/328是近似表述。

**可以确认版本间公式不同；无法确定哪一个与本次实际采集一致。** 目前可访问的是转换后JSON/BXH与NIfTI，仍缺少原始GE私有头来核对本研究MUSE序列的实际采集、重建和多shot含义。较新版本不自动等于已证实正确。本任务把0.119063 s作为预设敏感性约定，不作为其物理正确性的证明；五人的结果也不能证明其余所有P2都可以忽略。
