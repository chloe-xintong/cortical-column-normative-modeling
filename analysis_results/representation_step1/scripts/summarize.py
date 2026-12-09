"""Subject-paired bootstrap of repeated OOF losses and age representation report."""
import json
import platform
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.stats.multitest import multipletests

from prepare_inputs import ROOT, digest
from run_analysis import NAMES


def summarize():
    started = time.time()
    source = ROOT/'outputs/ridge'
    out = ROOT/'outputs/summary'
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(source.glob('oof_repeat_*.csv'))
    if len(files) != 20:
        raise RuntimeError(f'Expected 20 repetitions, found {len(files)}')
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if data.duplicated(['analysis','repeat','representation','subject_id']).any():
        raise AssertionError('Duplicate OOF prediction')
    assert len(data) == 2*20*196*len(NAMES)
    assert data.prediction.notna().all()
    data['ae'] = np.abs(data.prediction-data.age)
    data['se'] = (data.prediction-data.age)**2
    data['base_ae'] = np.abs(data.baseline_prediction-data.age)
    data['base_se'] = (data.baseline_prediction-data.age)**2
    identity = data.pivot(index=['analysis','repeat','subject_id'], columns='representation', values='prediction')
    assert (identity['R-col-full']-identity['R-col-pca-full']).abs().max() < 1e-10
    data.to_csv(out/'all_oof_predictions.csv', index=False)
    fold = data.drop_duplicates(['analysis','repeat','outer_fold','representation'])
    fold.to_csv(out/'fold_parameters.csv', index=False)
    metrics = []
    for (analysis, repeat, name), d in data.groupby(['analysis','repeat','representation']):
        variance = np.mean((d.age-d.age.mean())**2)
        metrics.append({'analysis':analysis,'repeat':repeat,'representation':name,
                        'mae':d.ae.mean(),'baseline_mae':d.base_ae.mean(),
                        'r2':1-d.se.mean()/variance,'delta_r2':(d.base_se-d.se).mean()/variance})
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out/'repeat_metrics.csv', index=False)
    rng = np.random.default_rng(20261202)
    samples = rng.integers(0, 196, size=(10000,196))
    features = dict(zip(NAMES, [68,1428,4687,98427,4687,9374,14061,18748,98427]))
    summary, comparisons, saved = [], [], {}
    for analysis in ['primary','thickness_adjusted']:
        part = data[data.analysis.eq(analysis)]
        subject = part.groupby(['subject_id','representation'])[['age','ae','se','base_ae','base_se']].mean()
        age = subject.xs(NAMES[0],level='representation').age.to_numpy()
        v = np.var(age)
        vb = np.var(age[samples],axis=1)
        matrices = {}
        for col in ['ae','se','base_ae','base_se']:
            matrices[col] = subject[col].unstack('representation')[NAMES].to_numpy()
        # Subject is the resampling unit; all repeats/folds remain paired.
        boots = {col: np.stack([matrices[col][:,j][samples].mean(axis=1) for j in range(len(NAMES))],axis=1) for col in matrices}
        saved[analysis] = matrices
        for j,name in enumerate(NAMES):
            m = metrics[metrics.analysis.eq(analysis)&metrics.representation.eq(name)]
            gate = bool(fold.loc[fold.analysis.eq(analysis)&fold.representation.eq(name),'variance_gate_passed'].all())
            dr2 = (boots['base_se'][:,j]-boots['se'][:,j])/vb
            summary.append({'analysis':analysis,'representation':name,'n':196,'features':features[name],
                            'mae':matrices['ae'][:,j].mean(),'mae_ci_low':np.quantile(boots['ae'][:,j],.025),
                            'mae_ci_high':np.quantile(boots['ae'][:,j],.975),'mae_repeat_sd':m.mae.std(),
                            'baseline_mae':matrices['base_ae'][:,j].mean(),'r2':1-matrices['se'][:,j].mean()/v,
                            'delta_r2':(matrices['base_se'][:,j]-matrices['se'][:,j]).mean()/v,
                            'delta_r2_ci_low':np.quantile(dr2,.025),'delta_r2_ci_high':np.quantile(dr2,.975),
                            'delta_r2_repeat_sd':m.delta_r2.std(),'variance_gate_all_folds':gate,
                            'alpha_boundary_fraction':fold.loc[fold.analysis.eq(analysis)&fold.representation.eq(name),'alpha_at_boundary'].mean(),
                            'alpha_lower_fraction':np.isclose(fold.loc[fold.analysis.eq(analysis)&fold.representation.eq(name),'alpha'],.001).mean(),
                            'alpha_upper_fraction':np.isclose(fold.loc[fold.analysis.eq(analysis)&fold.representation.eq(name),'alpha'],1000.).mean()})
        for j,name in enumerate(NAMES):
            if name in ['R-reg-mean','R-col-pca-full']:
                continue
            eligible = next(r['variance_gate_all_folds'] for r in summary if r['analysis']==analysis and r['representation']==name)
            # Age-primary superiority: lower MAE. Paired 95% CI and centered
            # one-sided bootstrap p under the boundary null, Holm across the
            # eligible superiority + noninferiority comparisons in each analysis.
            diff = boots['ae'][:,j]-boots['ae'][:,0]
            point = (matrices['ae'][:,j]-matrices['ae'][:,0]).mean()
            comparisons.append({'analysis':analysis,'representation':name,'reference':'R-reg-mean',
                                'test':'MAE_superiority','estimate':point,'ci_low':np.quantile(diff,.025),
                                'ci_high':np.quantile(diff,.975),'eligible':eligible,
                                'p_bootstrap':(1+np.sum(diff-point <= point))/10001})
            if name.startswith('R-col-pca-'):
                full = NAMES.index('R-col-full')
                diff = (boots['se'][:,full]-boots['se'][:,j])/vb
                point = (matrices['se'][:,full]-matrices['se'][:,j]).mean()/v
                comparisons.append({'analysis':analysis,'representation':name,'reference':'R-col-full',
                                    'test':'R2_noninferiority_margin_0.01','estimate':point,'ci_low':np.quantile(diff,.025),
                                    'ci_high':np.quantile(diff,.975),'eligible':eligible,
                                    'p_bootstrap':(1+np.sum(diff-point >= point+.01))/10001})
    summary = pd.DataFrame(summary)
    comparisons = pd.DataFrame(comparisons)
    comparisons['p_holm'] = np.nan
    for analysis in ['primary','thickness_adjusted']:
        ix = comparisons.index[comparisons.analysis.eq(analysis)&comparisons.eligible]
        comparisons.loc[ix,'p_holm'] = multipletests(comparisons.loc[ix,'p_bootstrap'],method='holm')[1]
    comparisons.to_csv(out/'paired_comparisons.csv',index=False)
    summary.to_csv(out/'representation_metrics.csv',index=False)
    thickness = []
    for j,name in enumerate(NAMES):
        diff = saved['thickness_adjusted']['ae'][:,j]-saved['primary']['ae'][:,j]
        b = diff[samples].mean(axis=1)
        thickness.append({'representation':name,'mae_adjusted_minus_primary':diff.mean(),
                          'ci_low':np.quantile(b,.025),'ci_high':np.quantile(b,.975)})
    thickness = pd.DataFrame(thickness)
    thickness.to_csv(out/'thickness_sensitivity_difference.csv',index=False)
    pca = pd.concat([pd.read_csv(p) for p in sorted(source.glob('pca_repeat_*.csv'))])
    pca.to_csv(out/'pca_variance_all_folds.csv',index=False)
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    for analysis,color in [('primary','#226c9d'),('thickness_adjusted','#b45935')]:
        s = summary[summary.analysis.eq(analysis)].set_index('representation').loc[NAMES]
        x = np.arange(len(s)) + (-.1 if analysis=='primary' else .1)
        axes[0].errorbar(x,s.delta_r2,yerr=[s.delta_r2-s.delta_r2_ci_low,s.delta_r2_ci_high-s.delta_r2],fmt='o',color=color,label=analysis,capsize=2)
    axes[0].set_xticks(np.arange(len(NAMES)),NAMES,rotation=65,ha='right')
    axes[0].axhline(0,color='gray',lw=.8)
    axes[0].set_ylabel('OOF incremental R² vs covariates')
    axes[0].legend(fontsize=8)
    outer = pca[pca.inner_fold.eq(-1)]
    for analysis,color in [('primary','#226c9d'),('thickness_adjusted','#b45935')]:
        a = outer[outer.analysis.eq(analysis)][[f'variance_k{k}' for k in range(1,22)]].to_numpy()
        axes[1].plot(np.arange(1,22),a.mean(axis=0),color=color,label=analysis)
        axes[1].fill_between(np.arange(1,22),a.min(axis=0),a.max(axis=0),color=color,alpha=.15)
    axes[1].axhline(.95,color='gray',ls='--')
    axes[1].set(xlabel='Retained depth PCs',ylabel='Training standardized-residual variance retained')
    fig.tight_layout()
    fig.savefig(out/'representation_comparison.png',dpi=200)
    fig.savefig(out/'representation_comparison.pdf')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,5))
    for analysis,color,offset in [('primary','#226c9d',-.1),('thickness_adjusted','#b45935',.1)]:
        s = summary[summary.analysis.eq(analysis)].set_index('representation').loc[NAMES]
        ax.errorbar(np.arange(len(s))+offset,s.mae,yerr=[s.mae-s.mae_ci_low,s.mae_ci_high-s.mae],fmt='o',capsize=3,color=color,label=analysis)
    ax.set_xticks(np.arange(len(NAMES)),NAMES,rotation=55,ha='right')
    ax.set_ylabel('OOF age MAE (years), subject-bootstrap 95% CI')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'age_mae_comparison.png',dpi=200)
    fig.savefig(out/'age_mae_comparison.pdf')
    plt.close(fig)
    cohort = pd.read_csv(ROOT/'outputs/inputs/cohort.csv')
    compact = summary[['analysis','representation','mae','mae_ci_low','mae_ci_high','mae_repeat_sd','r2',
                       'delta_r2','delta_r2_ci_low','delta_r2_ci_high','delta_r2_repeat_sd','variance_gate_all_folds']]
    def table(frame):
        def cell(value):
            if isinstance(value, (float, np.floating)):
                return f'{value:.4f}' if np.isfinite(value) else 'NA'
            return str(value).replace('|','\\|')
        rows = ['| '+' | '.join(frame.columns)+' |', '| '+' | '.join(['---']*len(frame.columns))+' |']
        rows += ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
        return '\n'.join(rows)
    conclusion = []
    for analysis in ['primary','thickness_adjusted']:
        s = summary[summary.analysis.eq(analysis)]
        best = s[s.variance_gate_all_folds].sort_values('mae').iloc[0]
        c = comparisons[comparisons.analysis.eq(analysis)&comparisons.eligible]
        superior = c[c.test.eq('MAE_superiority')&(c.ci_high<0)&(c.p_holm<.05)].representation.tolist()
        noninferior = c[c.test.eq('R2_noninferiority_margin_0.01')&(c.ci_low>-.01)&(c.p_holm<.05)].representation.tolist()
        failed = s[s.representation.str.match('R-col-pca-[1-4]$')&~s.variance_gate_all_folds].representation.tolist()
        conclusion += [f'- **{analysis}**：合格表征中最低 MAE 为 {best.representation}，{best.mae:.3f} 年（95% CI {best.mae_ci_low:.3f}–{best.mae_ci_high:.3f}）。',
                       f'  优于区域均值且通过 Holm：{superior or "无"}；PCA 达到辅助非劣效判据：{noninferior or "无"}。',
                       f'  未在所有内外训练折通过 95% 重建门槛、只作描述：{failed or "无"}。']
    boundary = summary[summary.analysis.eq('primary')].set_index('representation')
    report = ['# Step 1: log-MD representation age prediction', '',
              '## 1. 做了什么',
              '- 固定 Figure 5 CN196，年龄 28–78 岁；不分析认知。',
              '- 9 个表征，共用 20 次重复的外层 5 折和内层 5 折；内层 MSE 选 Ridge α。',
              '- 主分析协变量为性别、P2 vs 其他协议、覆盖率；厚度既不作为协变量，也不作为特征。',
              '- 厚度敏感性分析另加全局平均厚度；先 log 后空间/深度平均，全部拟合变换限训练折。',
              '- 每个被试先平均 20 次 OOF 损失，再按被试配对 bootstrap 10,000 次；重复间波动仅为稳定性描述。', '',
              '## 2. 关键结果', '', table(compact), '',
              'MAE CI 为被试 bootstrap；MAE SD 为 20 次重复的标准差。R² 根据重复 OOF 的平均平方损失计算，未先对预测求平均。', '',
              '### 厚度敏感性（调整后 MAE − 主分析 MAE）','',table(thickness),'',
              '## 3. 按判断标准得出的结论', '',
              '年龄为主要结局后，以相对区域均值的 MAE 降低判定优越性；PCA 相对全列的 R² −0.01 非劣效边界保留为辅助判据。',
              '正式比较要求所有内外层训练折均通过 95% 方差门槛；未通过的 k 只作描述。每个分析内部对合格优越性及非劣效检验一起做 Holm 校正。', '',
              *conclusion, '',
              table(comparisons), '',
              '只有相应 CI 越过预设边界且 Holm p < 0.05 才宣布成立。CI 包含 0 仅表示未检出差异，不证明等效；特征较少可作为操作选择，但不据此声称信息量等同。', '',
              '## 4. 异常或需要决定的问题', '',
              f'- 实际协议：{cohort.protocol.value_counts().to_dict()}；P3/P4 按确认并入 P1。',
              '- 固定 Figure 5 名单包含后续曾排除的 D0271、D0285；本次保留。原始年龄为 QIAL 匹配临床访视年龄。',
              '- 与旧 Figure 5 的数值比较需考虑本次 log 变换、协变量处理、α 网格和重复折设计不同。',
              '- 本分析的 pooling 指固定 DK 区域平均；没有叠加空间邻域平滑或规范模型参数池化。',
              '- PCA 是所有训练被试/节点共享的深度基，不保证 PC1/PC2 必然对应“水平/梯度”。保留 k 为预设 1–4，不用测试集选择 k。',
              f'- **α 端点情况：主分析全列下界 0.001 命中 {boundary.loc["R-col-full","alpha_lower_fraction"]:.0%}、上界 1000 命中 {boundary.loc["R-col-full","alpha_upper_fraction"]:.0%}；PCA-3 分别为 {boundary.loc["R-col-pca-3","alpha_lower_fraction"]:.0%} 和 {boundary.loc["R-col-pca-3","alpha_upper_fraction"]:.0%}。** 多数折接近无正则化，不能据此判断普遍需要更强正则化。候选结论条件于当前网格；后续可预先标记双向扩展网格的敏感性分析。本次未根据已见结果修改主要分析。',
              f'- 区域 profile 有 {boundary.loc["R-reg-prof","alpha_upper_fraction"]:.0%} 的外层折命中 α 上界，提示其最优值可能在当前网格之外；各表征最终排序仍需扩展网格敏感性确认。',
              '- 全 21 PC 数值恒等性由独立显式投影测试验证；正式运行复用等价全列核，避免重复求解。',
              '- PLS/弹性网络与不取 log 的 MD 敏感性尚未运行；按要求在主要分析及必须的厚度敏感性完成后停止。',
              '- Bootstrap CI 条件于已拟合 OOF 模型，不包含每次 bootstrap 重新训练的不确定性。', '',
              '## 5. 新增或修改的文件', '',
              '- scripts/prepare_inputs.py、run_analysis.py、test_pipeline.py、validate_real_inputs.py、validate_outputs.py、summarize.py；run_array.sbatch、config.json。',
              '- outputs/inputs/：固定名单、log 表征、输入 SHA256 和来源。',
              '- outputs/ridge/：各重复 OOF、内外层拆分、PCA 方差、运行元数据。',
              '- outputs/summary/：指标、配对比较、厚度差异、图及汇总元数据。',
              '- reports/step1_report.md：本报告。', '']
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/step1_report.md').write_text('\n'.join(report))
    metadata = {'status':'complete','bootstrap_repetitions':10000,'seed':20261202,
                'input_sha256':{str(p):digest(p) for p in files},'source_sha256':digest(Path(__file__)),
                'git_hash':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
                               'matplotlib':matplotlib.__version__,'statsmodels':statsmodels.__version__},
                'repeated_oof_full_pca_identity_max_error':float((identity['R-col-full']-identity['R-col-pca-full']).abs().max()),
                'elapsed_seconds':time.time()-started}
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (source/'run_metadata.json').write_text(json.dumps({'status':'complete','repeats':20,
        'per_repeat_metadata':[str(p) for p in sorted(source.glob('run_metadata_repeat_*.json'))]},indent=2)+'\n')
    overall = {'status':'primary and required thickness sensitivity complete',
               'git_hash':metadata['git_hash'],'environment':metadata['environment'],
               'source_sha256':{str(p):digest(p) for p in sorted((ROOT/'scripts').glob('*.py'))},
               'config_sha256':digest(ROOT/'config.json'),
               'data_provenance':str(ROOT/'outputs/inputs/run_metadata.json'),
               'inference_provenance':str(out/'run_metadata.json')}
    (ROOT/'outputs/run_metadata.json').write_text(json.dumps(overall,indent=2)+'\n')


if __name__ == '__main__':
    summarize()
