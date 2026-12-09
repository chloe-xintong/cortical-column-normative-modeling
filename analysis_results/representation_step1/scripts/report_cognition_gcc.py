"""Exploratory GCC OOF prediction report, with age and thickness adjustment."""
from prepare_inputs import ROOT


def write_report(metrics,contrasts,attenuation,out,root=ROOT):
    from summarize_cognition_gcc import table
    columns=['representation','features','delta_r2','delta_r2_ci_low','delta_r2_ci_high','delta_r2_repeat_sd',
             'r2','mae','mae_ci_low','mae_ci_high','mae_repeat_sd']
    requested=contrasts[contrasts.representation.eq('R-col-pca-3')&contrasts.reference.eq('R-reg-prof')]
    conclusions=[]
    for analysis in ['primary','without_thickness']:
        s=metrics[metrics.analysis.eq(analysis)]
        best=s[s.variance_gate_all_folds].sort_values('delta_r2',ascending=False).iloc[0]
        baseline_r2=float((s.r2-s.delta_r2).iloc[0])
        conclusions.append(f'- {analysis} 仅协变量基线：OOF R²={baseline_r2:.5f}，MAE={s.covariate_baseline_mae.iloc[0]:.5f} GCC 单位。')
        row=requested[requested.analysis.eq(analysis)].iloc[0]
        conclusions.append(f'- {analysis}：合格表征中最高 ΔR² 为 {best.representation}，{best.delta_r2:.5f}，95% CI [{best.delta_r2_ci_low:.5f}, {best.delta_r2_ci_high:.5f}]。这是描述性排序，未选择最终表征。')
        conclusions.append(f'  PCA-3 − 区域 profile 的配对 ΔR² 差值为 {row.delta_r2_difference:.5f}，95% CI [{row.ci_low:.5f}, {row.ci_high:.5f}]；单侧 bootstrap p={row.p_bootstrap:.5f}，Holm38 p={row.p_holm_38:.5f}；优越性判据通过：{bool(row.criterion_passed)}。')
        if (s.delta_r2_ci_high<0).all():
            conclusions.append('  所有表征的 ΔR² 点估计及当前条件 bootstrap CI 上界均低于 0；当前 MD+Ridge 没有改善仅协变量模型，不能据此声称总体中没有任何 MD–认知信息。PCA 对全列的非劣效也不构成正认知增量证据。')
    boundaries=metrics[['analysis','representation','alpha_lower_fraction','alpha_upper_fraction','variance_gate_all_folds']]
    report=['# 原始 MD 表征的 GCC 样本外预测','',
            '**探索性认知分析。** 根据用户请求，把结局改为 GCC；不使用年龄模型的预测或已选 α 代替认知模型。全部结论限于这 196 名 CN、当前模型和重采样方案。','',
            '## 1 做了什么',
            '- 使用固定 Figure 5 CN196；196 人 GCC 均完整，按原扫描匹配临床访视一对一合并，不填补认知结局。',
            '- 10 个表征：contrast 用 20–80% 的两个块，其他全部用 0–100% 的 21 深度。',
            '- 主分析协变量为年龄、性别、协议、覆盖率和全局厚度；去厚度敏感性保留其余协变量。厚度不是惩罚特征。',
            '- 沿用 20 次重复、外层 5 折和内层 5 折的受试者拆分；每个训练折重估填补、残差化、标准化、PCA 和 α。',
            '- 主指标 ΔR²，按被试 bootstrap 10,000 次；PCA-3 对区域 profile 的单侧配对检验及固定 Holm38 同时报告。','',
            '## 2 关键结果','',
            '### 主分析 调整年龄和厚度','',table(metrics[metrics.analysis.eq('primary')][columns]),'',
            '### 去厚度敏感性 仍调整年龄','',table(metrics[metrics.analysis.eq('without_thickness')][columns]),'',
            'ΔR² = R²(协变量加 MD 表征) − R²(仅协变量)。MAE 单位是原 GCC 分值，不是年。CI 是被试 bootstrap；repeat_sd 是 20 次重复交叉验证拆分的波动，不是 CI。先按被试平均 20 次 OOF 平方/绝对损失，未先平均预测。','',
            'ΔR²≤0 的点估计表示该表征在此运行中未改善仅协变量的预测；CI 跨 0 时不能确认稳定的增量，不能据此证明总体中不存在认知信息。','',
            '## 3 PCA3 与区域 profile 的 p 值','',table(requested),'',*conclusions,'',
            '检验效应为 ΔR²(PCA-3) − ΔR²(区域 profile)，正值有利于 PCA-3。原始 p 来自按被试配对的中心化单侧 bootstrap；不是把 20 次 CV 当作独立样本做 t 检验。CI 为 pointwise 95% 区间，Holm p 来自固定的 38 项比较族。','',
            '比较族含主分析及去厚度敏感性：每个分析 8 项相对区域均值、7 项相对区域 profile、4 项 PCA 对完整列的 ΔR² 非劣效，合计 38。未通过全部训练折 95% 方差门槛的 PCA 校正输入 p=1，不缩小族。PCA 非劣效边界 −0.01 仅用于 ΔR²，不用于 MAE。','',
            '### 厚度调整前后的表征优势','',table(attenuation),'',
            '优势减少量为去厚度分析减去包含厚度的主分析，正值才表示加入厚度后优势缩小。比例只描述点估计；CI 用配对被试重抽样，不作因果或中介比例解释。','',
            '## 4 质控和限制','',table(boundaries),'',
            '- α 网格为 10⁻⁶–10⁸，共 29 个值，按认知的内层 MSE 重新选择。下界与上界命中分开报告；年龄模型的低 α 平台结论不能直接迁移到 GCC。',
            '- 本次认知模型频繁命中 α 上界；更强惩罚的极限是 MD 权重趋零、回到仅协变量模型。本次没有根据结果继续扩网格，结论限定当前设定，不将小的负增量解释为总体中完全无认知信息。',
            '- 每折 y 和 X 的协变量回归均仅拟合训练集，预测加回训练折的协变量预测；年龄不会作为 MD 惩罚特征，GCC 也不用于估计 PCA 基。',
            '- 源输入沿用既有清洗与缺失结构，固定保留原 CN196，包括 D0271/D0285。P3/P4 并入 P1 的协议规则不变。',
            '- GCC 源字段是 Global_Cognition_Composite；MoCA 本次未运行。未做结局截尾、极端值排除或认知分数填补。',
            '- Bootstrap CI 条件于现有 OOF 拟合，没有每次重新训练。这是已见年龄结果后开展的探索性认知分析，不称为原始盲预注册。',
            '- 没有运行规范模型或个体偏离评分，也没有自动选定 PCA-3。','',
            '## 5 新增文件','',
            '- config_cognition_gcc.json、run_cognition_gcc_array.sbatch：认知结局、协变量、混合深度和推断配置。',
            '- scripts/run_cognition_gcc.py、validate_cognition_gcc.py、summarize_cognition_gcc.py、report_cognition_gcc.py。',
            '- outputs/cognition_inputs/：按原顺序合并的 GCC、访视键和输入 SHA256。',
            '- outputs/ridge_cognition_gcc/、outputs/summary_cognition_gcc/：独立 OOF、完整内层曲线、折、PCA 方差、指标、p 值、图与元数据。',
            '- reports/step1_cognition_gcc_report.md：本报告。','']
    (root/'reports/step1_cognition_gcc_report.md').write_text('\n'.join(report))
