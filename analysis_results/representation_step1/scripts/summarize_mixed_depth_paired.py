"""Paired fixed-OOF inference for the requested mixed-depth comparison.

Retains the existing 38-slot family; this is a post-results mixed-depth
extension, not a new claim of prospective preregistration.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from prepare_inputs import ROOT, digest
from summarize_depth2080 import family, table


def main():
    paths = [ROOT / 'outputs' / s / 'all_oof_predictions.csv'
             for s in ['summary_expanded', 'summary_depth2080']]
    full, middle = [pd.read_csv(p) for p in paths]
    keys = ['analysis', 'repeat', 'subject_id']
    # Verify pairing against the full-depth reference before selecting contrast.
    ref = full[full.representation.eq('R-reg-mean')].set_index(keys).sort_index()
    contrast = middle[middle.representation.eq('R-contrast')].set_index(keys).sort_index()
    assert ref.index.equals(contrast.index)
    assert np.array_equal(ref.outer_fold, contrast.outer_fold)
    assert np.array_equal(ref.age, contrast.age)
    assert np.allclose(ref.baseline_prediction, contrast.baseline_prediction, atol=1e-12, rtol=0)
    data = pd.concat([full, contrast.reset_index()], ignore_index=True)
    assert len(data) == 2 * 20 * 196 * 10
    assert not data.duplicated(keys + ['representation']).any()
    assert data.groupby(keys).representation.nunique().eq(10).all()
    for col in ['age', 'outer_fold', 'baseline_prediction']:
        assert data.groupby(keys)[col].nunique().eq(1).all()
    assert data.groupby(['analysis', 'representation', 'subject_id']).repeat.nunique().eq(20).all()
    data['se'] = (data.prediction - data.age) ** 2
    data['base_se'] = (data.baseline_prediction - data.age) ** 2
    metrics = pd.read_csv(ROOT / 'outputs/summary_mixed_depth/mixed_depth_representation_metrics.csv')
    samples = np.random.default_rng(20261202).integers(0, 196, size=(10000, 196))
    stores = {}
    for analysis in ['primary', 'thickness_adjusted']:
        d = data[data.analysis.eq(analysis)]
        subject = d.groupby(['subject_id', 'representation'])[['age', 'se', 'base_se']].mean()
        se = subject.se.unstack('representation')
        age = subject.age.unstack('representation').loc[se.index, 'R-reg-mean'].to_numpy()
        assert len(age) == 196
        boot = {name: se[name].to_numpy()[samples].mean(axis=1) for name in se.columns}
        stores[analysis] = (se, np.var(age), boot, np.var(age[samples], axis=1))
        # Reproduce every marginal point estimate and CI in the user's table.
        base = subject.base_se.unstack('representation')
        for name in se.columns:
            m = metrics[metrics.analysis.eq(analysis) & metrics.representation.eq(name)].iloc[0]
            estimate = (base[name] - se[name]).mean() / np.var(age)
            bd = (base[name].to_numpy()[samples].mean(axis=1) - boot[name]) / stores[analysis][3]
            assert np.isclose(estimate, m.delta_r2, atol=1e-12)
            assert np.allclose(np.quantile(bd, [.025, .975]), [m.delta_r2_ci_low, m.delta_r2_ci_high], atol=1e-12)
    rows = []
    for analysis, name, reference, test, margin in family():
        se, variance, boot, vboot = stores[analysis]
        estimate = (se[reference] - se[name]).mean() / variance
        draws = (boot[reference] - boot[name]) / vboot
        # One-sided percentile-bootstrap tail, consistent with the percentile CI.
        # This is not a null-centered bootstrap test: the previous expression
        # draws-estimate <= margin-estimate algebraically reduces to this tail.
        p = (1 + np.count_nonzero(draws <= margin)) / (len(draws) + 1)
        eligible = bool(metrics.loc[metrics.analysis.eq(analysis) & metrics.representation.eq(name), 'variance_gate_all_folds'].iloc[0])
        rows.append(dict(analysis=analysis, representation=name, reference=reference,
                         test=test, margin=margin, delta_r2_difference=estimate,
                         ci_low=np.quantile(draws, .025), ci_high=np.quantile(draws, .975),
                         eligible=eligible, p_bootstrap=p, p_holm_input=p if eligible else 1.))
    result = pd.DataFrame(rows)
    assert len(result) == 38
    result['p_holm_38'] = multipletests(result.p_holm_input, method='holm')[1]
    result['criterion_passed'] = result.eligible & (result.ci_low > result.margin) & (result.p_holm_38 < .05)
    out = ROOT / 'outputs/summary_mixed_depth_paired'
    out.mkdir(exist_ok=True)
    result.to_csv(out / 'paired_delta_r2_comparisons.csv', index=False)
    primary = result[result.analysis.eq('primary')]
    columns = ['representation', 'delta_r2_difference', 'ci_low', 'ci_high', 'eligible', 'p_holm_38', 'criterion_passed']
    identity = data.pivot(index=keys, columns='representation', values='prediction')
    max_error = float(abs(identity['R-col-full'] - identity['R-col-pca-full']).max())
    assert max_error < 1e-10
    report = ['# 混合深度年龄预测：配对 ΔR² 差值', '',
              'R-contrast 使用 20–80%，其他表征使用 0–100% 的 21 层；196 名 CN、20 次重复五折的既有 OOF 预测。已逐被试及重复核对年龄、外层折和协变量基线预测一致，并复现混合深度表中全部边际 ΔR² 及其 CI。', '',
              '差值定义为 ΔR²(X) − ΔR²(reference)，正值有利于 X。每名被试先平均 20 次 OOF 平方损失，再按被试共同重采样 10,000 次（seed=20261202），每次重算年龄方差；不平均预测后再算损失，不把重复预测或折当独立样本。', '',
              '## 主分析：相对区域均值', '', table(primary[primary.reference.eq('R-reg-mean')][columns]), '',
              'PCA-full（21）是恒等性控制，不新增假设检验；其相对区域均值的点估计及区间等同完整列。', '',
              '## 主分析：PCA 相对完整列的非劣效', '', table(primary[primary.test.eq('noninferiority')][columns]), '',
              '非劣效边界为 −0.01。criterion_passed 要求全部训练折方差门槛通过、pointwise 95% CI 下限 > −0.01 且 Holm p < 0.05。PCA-1、PCA-2 仅描述，保留校正槽位并输入 p=1。PCA-full 与完整列的最大逐次预测差为 '+f'{max_error:.3g}。', '',
              '## 推断范围与校正', '',
              'CI 为逐比较的 percentile 95% 区间，并非 Holm 同时置信区间。Holm 对一个固定 38 项家族校正：每种分析 8 项相对区域均值、7 项相对区域 profile、4 项 PCA 非劣效，包含厚度敏感性；完整结果见 CSV。优越性为单侧 >0；非劣效为单侧 >−0.01。p 值采用同一组 bootstrap 差值的单侧 percentile 下尾概率：(1 + 次数[差值 ≤ 边界]) / 10001。它与 CI 使用同一重采样分布，是近似 bootstrap 尾概率，并非居中零假设 bootstrap、置换检验或校正 t 检验。此前“居中零假设”文字说明不准确：代码两侧减去同一估计量会抵消，本次修正说明，数值不变。旧脚本的反射上尾结果未移植至本表。', '',
              '该混合深度比较是在结果已见后按用户请求扩展。保留既有边界、方差门槛和 38 项校正规则，不将它称为原始盲预注册。固定 OOF bootstrap 条件于现有训练结果和拆分，未重训，不能涵盖重新抽取训练集并重训的全部不确定性。', '',
              '## 区域 profile 对照及厚度敏感性', '', table(result), '']
    (ROOT / 'reports/step1_mixed_depth_paired.md').write_text('\n'.join(report))
    meta = dict(bootstrap_seed=20261202, bootstrap_repetitions=10000, unit='subject',
                holm_family_size=38, retraining=False, pairing_checks_passed=True,
                marginal_metrics_reproduced=True, ci='pointwise percentile 95%',
                p_value='one-sided percentile bootstrap lower tail: (1 + count(draw <= margin))/(B+1)',
                method_description_corrected=True,
                input_sha256={str(p): digest(p) for p in paths + [ROOT / 'outputs/summary_mixed_depth/mixed_depth_representation_metrics.csv']},
                source_sha256=digest(__file__))
    (out / 'run_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(primary[primary.reference.eq('R-reg-mean') | primary.test.eq('noninferiority')].to_string(index=False))


if __name__ == '__main__':
    main()
