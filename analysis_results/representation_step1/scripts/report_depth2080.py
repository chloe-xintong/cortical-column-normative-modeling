"""Report the requested 13-depth comparison and the new column contrast."""
import pandas as pd
from prepare_inputs import ROOT


def write_report(metrics,contrasts,attenuation,out,root=ROOT):
    from summarize_depth2080 import table
    main=metrics[metrics.analysis.eq('primary')]
    sensitivity=metrics[metrics.analysis.eq('thickness_adjusted')]
    compact=['representation','features','delta_r2','delta_r2_ci_low','delta_r2_ci_high','delta_r2_repeat_sd',
             'mae','mae_ci_low','mae_ci_high','mae_repeat_sd']
    selected=contrasts[contrasts.representation.isin(['R-contrast','R-col-pca-2','R-col-pca-3'])]
    old=pd.read_csv(root/'outputs/summary_expanded/representation_metrics.csv')
    comparison=metrics.merge(old[['analysis','representation','delta_r2','mae']],on=['analysis','representation'],
                             how='inner',suffixes=('_depth2080','_depth0100'),validate='one_to_one')
    comparison=comparison[['analysis','representation','delta_r2_depth2080','delta_r2_depth0100','mae_depth2080','mae_depth0100']]
    comparison.to_csv(out/'descriptive_depth_range_comparison.csv',index=False)
    findings=[]
    for analysis in ['primary','thickness_adjusted']:
        s=metrics[metrics.analysis.eq(analysis)&metrics.variance_gate_all_folds]
        best=s.sort_values('delta_r2',ascending=False).iloc[0]
        findings.append(f'- {analysis}：合格表征中最高 ΔR² 为 {best.representation}，{best.delta_r2:.5f}，MAE={best.mae:.3f} 年。排序为描述性结果，表征仍标记候选。')
        for name in ['R-contrast','R-col-pca-2','R-col-pca-3']:
            for reference in ['R-reg-mean','R-reg-prof']:
                row=contrasts[contrasts.analysis.eq(analysis)&contrasts.representation.eq(name)&contrasts.reference.eq(reference)].iloc[0]
                findings.append(f'  {name} 相对 {reference}：ΔR² 差值 {row.delta_r2_difference:.5f}，95% CI [{row.ci_low:.5f}, {row.ci_high:.5f}]，Holm38 p={row.p_holm_38:.5f}；优越性判据通过：{bool(row.criterion_passed)}。')
    boundaries=metrics[['analysis','representation','alpha_lower_fraction','alpha_upper_fraction','variance_gate_all_folds']]
    report=['# 深度 20 至 80 百分比的 MD 年龄表征比较','',
            '**状态：候选，待确认。** 本次在已见历史结果后，按用户新增深度限制和 contrast 定义重算全部表征；38 项比较族在重跑前固定。历史 21 深度结果保留。','',
            '## 1 做了什么',
            '- Figure 5 固定 CN196，原有 20 次重复外层 5 折与内层 5 折；逐一核对所有拆分未变。',
            '- 所有区域和列表征仅用原索引 4–16，即 pial→white 方向的 20–80%，共 13 个深度。',
            '- 新增每个 ico4 节点一个 R-contrast，共 4,687 维；外块原索引 4–7，内块原索引 13–16。',
            '- log → 表征构建 → 训练折填补、协变量残差化、标准化 → 折内 PCA；PC 不再逐成分标准化。',
            '- α 为 10⁻⁶–10⁸ 的 29 个值；主指标 ΔR²，辅助 MAE；同时运行全局厚度协变量敏感性。','',
            '## 2 关键结果','',table(main[compact]),'',
            '### 厚度调整结果','',table(sensitivity[compact]),'',
            'ΔR² = R²(协变量加表征) − R²(仅协变量)。CI 为按被试配对 bootstrap 10,000 次所得 pointwise 95% CI；repeat_sd 是 20 次交叉验证拆分的波动，不是 CI。每个被试先平均 20 次 OOF 损失，再计算指标，未先平均预测。','',
            '区域均值为 68 维；区域 profile 为 68×13=884 维；列均值为 4,687 维；完整列为 4,687×13=60,931 维。PCA k=1–4，全成分控制 k=13。全局厚度在主分析中既不是协变量也不是特征。','',
            'R-contrast = mean(log MD[4,5,6,7]) − mean(log MD[13,14,15,16])。它是平均对数之差，不是先求原始 MD 块均值再取 log，也不是先标准化各深度再作差。两个块各需 4 个深度完整，否则特征记缺失、再按训练折填补；两块不重叠。正值表示 pial 侧块 log MD 更高。','',
            '### 厚度调整引起的优势变化','',table(attenuation),'',
            '分别量化 PCA-3 与 R-contrast 相对两种区域基线的优势。优势减少为未调整减去调整后，正值表示缩小；比例仅描述点估计，不作因果或中介比例解释，须同时查看减少量 CI。','',
            '## 3 按判断标准得出的结论','',*findings,'',table(selected),'',
            '完整 38 项比较保存在 primary_delta_r2_comparisons.csv。固定比较族包含主分析和厚度敏感性：每个分析相对区域均值 8 项、相对区域 profile 7 项、PCA-1–4 相对全列非劣效 4 项，合计 2×(8+7+4)=38。contrast 不新增非劣效检验。未通过全部内外训练折 95% 方差门槛的 PCA 只描述，Holm 输入 p=1，不缩小比较族。','',
            '所有检验均按 ΔR² 差值，正值有利于被比较表征；非劣效界为 −0.01，不套用于 MAE。非劣效只支持容许损失下的简约性讨论，不证明优越；CI 跨 0 不证明等效。正式判据同时要求 gate、CI 下限超过边界和 Holm p<0.05。','',
            '## 4 异常或需要决定的问题','',table(boundaries),'',
            '- α 下界为 10⁻⁶、上界为 10⁸，端点按方向分别报告，不自动看到结果后反复扩网格。',
            '- 全 13 PC 的显式正交投影须与 13 深度完整列预测误差 <1e-10；正式模型复用等价核。',
            '- 原始 0–100% 的数据文件只作只读来源；所有模型、PCA、均值和 contrast 均从选定的 13 深度构建，不使用两端深度。',
            '- 输入沿用既有 21 深度清洗及缺失结构；没有按 13 深度重新判断 column_valid 或恢复先前整列剔除的节点。本次是固定清洗规则下的深度与表征比较，缺失结构仍可能反映原清洗规则。',
            '- 历史 21 深度结果不混入当前 Holm 比较族。新旧深度范围指标对照仅描述，保存于 descriptive_depth_range_comparison.csv；未据此作额外显著性声明。',
            '- 95% 方差门槛是在本次 13 深度标准化残差上重新计算，旧 21 深度下的合格 k 不直接继承。',
            '- Bootstrap CI 条件于 OOF 拟合；没有每次重训。若后续正式选择 PC 表征，另需完成 PC 得分规范模型校准。PLS/弹性网络及原始尺度 MD 敏感性尚未运行。','',
            '## 5 新增或修改的文件','',
            '- config_depth2080.json、run_depth2080_array.sbatch：深度、contrast、38 项比较族和运行配置。',
            '- scripts/run_depth2080.py、test_depth2080.py、validate_depth2080.py：模型、端点/符号/log 顺序/无泄露测试和实际数据检查。',
            '- scripts/summarize_depth2080.py、report_depth2080.py：指标、双基线推断、厚度变化、报告与图。',
            '- outputs/ridge_depth2080/、outputs/summary_depth2080/：独立的 OOF、内层曲线、PCA 方差、拆分及元数据。',
            '- reports/step1_report_depth2080.md：本报告。','']
    (root/'reports/step1_report_depth2080.md').write_text('\n'.join(report))
