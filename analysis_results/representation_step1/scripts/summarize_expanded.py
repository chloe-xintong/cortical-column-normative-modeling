"""Expanded-grid amendment: primary delta-R2, two references, fixed Holm34."""
import json
import platform
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from prepare_inputs import ROOT, FEATURE, digest
from run_analysis import NAMES

ANALYSES = ['primary','thickness_adjusted']
REFERENCES = ['R-reg-mean','R-reg-prof']
FEATURES = dict(zip(NAMES,[68,1428,4687,98427,4687,9374,14061,18748,98427]))


def family():
    """13 superiority + 4 noninferiority per analysis; no reversed duplicate."""
    tests = []
    for analysis in ANALYSES:
        for reference in REFERENCES:
            for name in NAMES:
                if name in [reference,'R-col-pca-full']:
                    continue
                if reference=='R-reg-prof' and name=='R-reg-mean':
                    continue
                tests.append((analysis,name,reference,'superiority',0.))
        for k in range(1,5):
            tests.append((analysis,f'R-col-pca-{k}','R-col-full','noninferiority',-.01))
    assert len(tests)==34 and len(set(tests))==34
    return tests


def table(frame):
    def cell(v):
        if isinstance(v,(float,np.floating)):
            return f'{v:.5f}' if np.isfinite(v) else 'NA'
        return str(v).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def summarize():
    started = time.time()
    source,out = ROOT/'outputs/ridge_expanded',ROOT/'outputs/summary_expanded'
    out.mkdir(parents=True,exist_ok=True)
    config_path = ROOT/'config_expanded.json'
    config_hash = digest(config_path)
    files = [source/f'oof_repeat_{r:02d}.csv' for r in range(20)]
    data = pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert len(data)==70560 and not data.duplicated(['analysis','repeat','subject_id','representation']).any()
    for repeat in range(20):
        meta = json.loads((source/f'run_metadata_repeat_{repeat:02d}.json').read_text())
        assert meta['config_sha256']==config_hash
    data['ae'],data['se'] = abs(data.prediction-data.age),(data.prediction-data.age)**2
    data['base_ae'],data['base_se'] = abs(data.baseline_prediction-data.age),(data.baseline_prediction-data.age)**2
    identity = data.pivot(index=['analysis','repeat','subject_id'],columns='representation',values='prediction')
    identity_error = float(abs(identity['R-col-full']-identity['R-col-pca-full']).max())
    assert identity_error < 1e-10
    fold = data.drop_duplicates(['analysis','repeat','outer_fold','representation'])
    fold.to_csv(out/'fold_parameters.csv',index=False)
    data.to_csv(out/'all_oof_predictions.csv',index=False)
    repeats = []
    for (analysis,repeat,name),d in data.groupby(['analysis','repeat','representation']):
        v = np.var(d.age)
        repeats.append({'analysis':analysis,'repeat':repeat,'representation':name,
                        'delta_r2':(d.base_se-d.se).mean()/v,'r2':1-d.se.mean()/v,'mae':d.ae.mean()})
    repeats = pd.DataFrame(repeats)
    repeats.to_csv(out/'repeat_metrics.csv',index=False)
    samples = np.random.default_rng(20261202).integers(0,196,size=(10000,196))
    stores,metrics = {},[]
    for analysis in ANALYSES:
        subject = data[data.analysis.eq(analysis)].groupby(['subject_id','representation'])[['age','ae','se','base_se','base_ae']].mean()
        age = subject.xs('R-reg-mean',level='representation').age.to_numpy()
        variance,vboot = np.var(age),np.var(age[samples],axis=1)
        values = {col:subject[col].unstack('representation')[NAMES].to_numpy() for col in ['ae','se','base_se','base_ae']}
        boot = {col:np.column_stack([values[col][:,j][samples].mean(axis=1) for j in range(9)]) for col in values}
        stores[analysis] = {'values':values,'boot':boot,'variance':variance,'vboot':vboot}
        for j,name in enumerate(NAMES):
            f = fold[fold.analysis.eq(analysis)&fold.representation.eq(name)]
            r = repeats[repeats.analysis.eq(analysis)&repeats.representation.eq(name)]
            dr = (boot['base_se'][:,j]-boot['se'][:,j])/vboot
            metrics.append({'analysis':analysis,'representation':name,'features':FEATURES[name],
                            'delta_r2':(values['base_se'][:,j]-values['se'][:,j]).mean()/variance,
                            'delta_r2_ci_low':np.quantile(dr,.025),'delta_r2_ci_high':np.quantile(dr,.975),
                            'delta_r2_repeat_sd':r.delta_r2.std(),'r2':1-values['se'][:,j].mean()/variance,
                            'mae':values['ae'][:,j].mean(),'mae_ci_low':np.quantile(boot['ae'][:,j],.025),
                            'mae_ci_high':np.quantile(boot['ae'][:,j],.975),'mae_repeat_sd':r.mae.std(),
                            'covariate_baseline_mae':values['base_ae'][:,j].mean(),
                            'variance_gate_all_folds':bool(f.variance_gate_passed.all()),
                            'alpha_lower_fraction':f.alpha_at_lower.mean(),'alpha_upper_fraction':f.alpha_at_upper.mean()})
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out/'representation_metrics.csv',index=False)
    contrasts,aux = [],[]
    for analysis,name,reference,test,margin in family():
        s = stores[analysis];v,b = s['values'],s['boot'];j,i = NAMES.index(name),NAMES.index(reference)
        estimate = (v['se'][:,i]-v['se'][:,j]).mean()/s['variance']
        bootdiff = (b['se'][:,i]-b['se'][:,j])/s['vboot']
        p = (1+np.sum(bootdiff-estimate >= estimate-margin))/10001
        eligible = bool(metrics.loc[metrics.analysis.eq(analysis)&metrics.representation.eq(name),'variance_gate_all_folds'].iloc[0])
        contrasts.append({'analysis':analysis,'representation':name,'reference':reference,'test':test,'margin':margin,
                          'delta_r2_difference':estimate,'ci_low':np.quantile(bootdiff,.025),'ci_high':np.quantile(bootdiff,.975),
                          'eligible':eligible,'p_bootstrap':p,'p_holm_input':p if eligible else 1.})
        if test=='superiority':
            mae = (v['ae'][:,j]-v['ae'][:,i]).mean()
            bootmae = b['ae'][:,j]-b['ae'][:,i]
            aux.append({'analysis':analysis,'representation':name,'reference':reference,'mae_difference':mae,
                        'ci_low':np.quantile(bootmae,.025),'ci_high':np.quantile(bootmae,.975)})
    contrasts = pd.DataFrame(contrasts)
    contrasts['p_holm_34'] = multipletests(contrasts.p_holm_input,method='holm')[1]
    contrasts['criterion_passed'] = contrasts.eligible&(contrasts.ci_low>contrasts.margin)&(contrasts.p_holm_34<.05)
    contrasts.to_csv(out/'primary_delta_r2_comparisons.csv',index=False)
    pd.DataFrame(aux).to_csv(out/'auxiliary_mae_comparisons.csv',index=False)
    attenuation = []
    for reference in REFERENCES:
        i,j = NAMES.index(reference),NAMES.index('R-col-pca-3')
        points,boots = {},{}
        for analysis in ANALYSES:
            s = stores[analysis];v,b = s['values'],s['boot']
            points[analysis] = [(v['se'][:,i]-v['se'][:,j]).mean()/s['variance'],(v['ae'][:,i]-v['ae'][:,j]).mean()]
            boots[analysis] = [(b['se'][:,i]-b['se'][:,j])/s['vboot'],b['ae'][:,i]-b['ae'][:,j]]
        for pos,metric in enumerate(['delta_r2_advantage','mae_advantage_years']):
            a,c = points['primary'][pos],points['thickness_adjusted'][pos]
            diff = boots['primary'][pos]-boots['thickness_adjusted'][pos]
            attenuation.append({'reference':reference,'metric':metric,'primary_advantage':a,'adjusted_advantage':c,
                                'advantage_reduction':a-c,'ci_low':np.quantile(diff,.025),'ci_high':np.quantile(diff,.975),
                                'fraction_reduction_descriptive':(a-c)/a if a>0 else np.nan})
    attenuation = pd.DataFrame(attenuation)
    attenuation.to_csv(out/'thickness_advantage_attenuation.csv',index=False)
    curves = pd.concat([pd.read_csv(source/f'inner_alpha_curves_repeat_{r:02d}.csv') for r in range(20)])
    curves.to_csv(out/'inner_alpha_curves.csv',index=False)
    changes = []
    for repeat in range(20):
        old = pd.read_csv(ROOT/f'outputs/ridge/oof_repeat_{repeat:02d}.csv').drop_duplicates(['analysis','outer_fold','representation'])
        new = fold[fold.repeat.eq(repeat)]
        for row in old.itertuples():
            f = new[new.analysis.eq(row.analysis)&new.outer_fold.eq(row.outer_fold)&new.representation.eq(row.representation)].iloc[0]
            c = curves[curves.repeat.eq(repeat)&curves.analysis.eq(row.analysis)&curves.outer_fold.eq(row.outer_fold)&curves.representation.eq(row.representation)]
            oldloss = c.loc[np.isclose(c.alpha,row.alpha,atol=0,rtol=1e-10),'inner_mse'].iloc[0]
            improvement = oldloss-c.inner_mse.min()
            assert improvement >= -1e-8
            changes.append({'analysis':row.analysis,'repeat':repeat,'outer_fold':row.outer_fold,'representation':row.representation,
                            'old_alpha':row.alpha,'expanded_alpha':f.alpha,'inner_mse_improvement':improvement})
    pd.DataFrame(changes).to_csv(out/'grid_selection_changes.csv',index=False)
    pca = pd.concat([pd.read_csv(source/f'pca_repeat_{r:02d}.csv') for r in range(20)])
    pca.to_csv(out/'pca_variance_all_folds.csv',index=False)
    plot_results(metrics,pca,out)
    write_report(metrics,contrasts,attenuation,out)
    metadata = {'status':'complete; representations remain candidates pending confirmation','config_sha256':config_hash,
                'primary_metric':'delta_r2','holm_family_size':34,'bootstrap_unit':'subject','bootstrap_repetitions':10000,
                'bootstrap_seed':20261202,'repeated_oof_identity_max_error':identity_error,
                'input_sha256':{str(p):digest(p) for p in files},'source_sha256':digest(__file__),
                'figure5_context_sha256':{str(p):digest(p) for p in [FEATURE.parent/'summary_lsqr/model_summary.csv',FEATURE.parent/'stability_lsqr/predefined_paired_bootstrap.csv']},
                'git_hash':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},
                'elapsed_seconds':time.time()-started}
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (source/'run_metadata.json').write_text(json.dumps({'status':'complete','repeats':20,'config_sha256':config_hash,
        'per_repeat_metadata':[str(source/f'run_metadata_repeat_{r:02d}.json') for r in range(20)]},indent=2)+'\n')


def plot_results(metrics,pca,out):
    fig,axes = plt.subplots(1,2,figsize=(14,5))
    for analysis,color,offset in [('primary','#226c9d',-.1),('thickness_adjusted','#b45935',.1)]:
        s = metrics[metrics.analysis.eq(analysis)].set_index('representation').loc[NAMES]
        axes[0].errorbar(np.arange(9)+offset,s.delta_r2,yerr=[s.delta_r2-s.delta_r2_ci_low,s.delta_r2_ci_high-s.delta_r2],fmt='o',color=color,label=analysis,capsize=2)
        d = pca[pca.analysis.eq(analysis)&pca.inner_fold.eq(-1)][[f'variance_k{k}' for k in range(1,22)]].to_numpy()
        axes[1].plot(np.arange(1,22),d.mean(axis=0),color=color,label=analysis)
        axes[1].fill_between(np.arange(1,22),d.min(axis=0),d.max(axis=0),color=color,alpha=.15)
    axes[0].set_xticks(np.arange(9),NAMES,rotation=60,ha='right')
    axes[0].set_ylabel('OOF delta R² vs covariates; subject-bootstrap 95% CI')
    axes[0].axhline(0,color='gray',lw=.8);axes[0].legend(fontsize=8)
    axes[1].set(xlabel='Retained PCs',ylabel='Training standardized residual variance')
    axes[1].axhline(.95,color='gray',ls='--')
    fig.tight_layout()
    fig.savefig(out/'primary_delta_r2_and_variance.png',dpi=200)
    fig.savefig(out/'primary_delta_r2_and_variance.pdf')
    plt.close(fig)


def write_report(metrics,contrasts,attenuation,out):
    fig5_path = FEATURE.parent/'stability_lsqr/predefined_paired_bootstrap.csv'
    fig5 = pd.read_csv(fig5_path)
    fig5 = fig5[fig5.representation_a.eq('regional_profile')&fig5.representation_b.eq('ico4_md')].iloc[0]
    conclusions = []
    for analysis in ANALYSES:
        s = metrics[metrics.analysis.eq(analysis)]
        best = s[s.variance_gate_all_folds].sort_values('delta_r2',ascending=False).iloc[0]
        conclusions.append(f'- {analysis}：合格表征中最高 ΔR² 为 {best.representation}，{best.delta_r2:.5f}，95% CI [{best.delta_r2_ci_low:.5f}, {best.delta_r2_ci_high:.5f}]。这是当前网格排序，不宣布最终选择。')
        for reference in REFERENCES:
            d = contrasts[contrasts.analysis.eq(analysis)&contrasts.reference.eq(reference)&contrasts.representation.eq('R-col-pca-3')].iloc[0]
            conclusions.append(f'  PCA-3 相对 {reference} 的 ΔR² 差值 {d.delta_r2_difference:.5f}，95% CI [{d.ci_low:.5f}, {d.ci_high:.5f}]；Holm34 p={d.p_holm_34:.5f}，优越性判据：{bool(d.criterion_passed)}。')
        d = contrasts[contrasts.analysis.eq(analysis)&contrasts.test.eq('noninferiority')&contrasts.representation.eq('R-col-pca-3')].iloc[0]
        conclusions.append(f'  PCA-3 相对全列的 ΔR² 差值 {d.delta_r2_difference:.5f}，95% CI [{d.ci_low:.5f}, {d.ci_high:.5f}]；Holm34 p={d.p_holm_34:.5f}，−0.01 非劣效判据：{bool(d.criterion_passed)}。该证据支持简约性讨论，不证明性能更优。')
    compact = metrics[['analysis','representation','delta_r2','delta_r2_ci_low','delta_r2_ci_high','delta_r2_repeat_sd','mae','mae_ci_low','mae_ci_high','mae_repeat_sd']]
    boundaries = metrics[['analysis','representation','alpha_lower_fraction','alpha_upper_fraction','variance_gate_all_folds']]
    old = pd.read_csv(ROOT/'outputs/summary/representation_metrics.csv')
    old_profile = old[old.analysis.eq('primary')&old.representation.eq('R-reg-prof')].iloc[0]
    new_profile = metrics[metrics.analysis.eq('primary')&metrics.representation.eq('R-reg-prof')].iloc[0]
    attenuation_text = []
    for row in attenuation.itertuples():
        attenuation_text.append(f'- 相对 {row.reference}，{row.metric} 从 {row.primary_advantage:.5f} 缩小到 {row.adjusted_advantage:.5f}，点估计减少 {row.fraction_reduction_descriptive:.1%}；绝对减少的 95% CI [{row.ci_low:.5f}, {row.ci_high:.5f}]。')
    report = ['# 扩展网格的 MD 年龄表征比较','', '**状态：候选，待确认。** 本次是在已见窄网格结果后固定的重跑修订，不能称为原始盲预注册。', '',
              '## 1 做了什么',
              '- 复用 Figure 5 CN196 的原有数据、20 次重复外层 5 折及内层 5 折；逐一核对拆分完全相同。',
              '- α 双向扩展为 10⁻⁶ 至 10⁸，共 29 个值；内层仍按 MSE 选 α，保存完整曲线。',
              '- 主指标恢复为年龄 OOF ΔR²；MAE 为辅助；同时列出区域均值与区域 21 深度 profile 两种基线。',
              '- 主分析不含厚度；敏感性另加全局厚度。预处理、PCA 均只拟合训练折。',
              '- 被试配对 bootstrap 10,000 次；固定 34 项 Holm 族包括厚度敏感性。', '',
              '## 2 关键结果', '', table(compact), '',
              'ΔR² = R²(协变量加表征) − R²(仅协变量)。CI 来自按被试 bootstrap；repeat_sd 仅是 20 次 CV 拆分变异，不是 CI。先平均每个被试的 OOF 损失，再计算指标；没有先平均预测。', '',
              '区域均值为 68 个标量；区域 profile 为 68×21，保留深度信息。两种基线分别回答相对区域标量的信息增益、相对保留深度的区域表征的信息增益。旧 Fig 5 的 MAE 数值还受 log、协变量、α 和折设计差异影响，不能直接横比。', '',
              f'核对旧 Fig 5 保存的配对表：区域 profile − ico4 的 MAE 差 {fig5.delta_mae_a_minus_b:.6f} 年，95% CI [{fig5.ci95_lower:.6f}, {fig5.ci95_upper:.6f}]，原始双侧 p={fig5.bootstrap_two_sided_p:.6f}、BH-FDR q={fig5.fdr_bh_q:.6f}。该表中的未显著指 FDR 校正后未达 0.05，原始 CI 未跨零。来源：`{fig5_path}`。', '',
              '### 厚度调整引起的 PCA3 优势变化','',table(attenuation),'',
              *attenuation_text,'',
              '优势减少为未调整优势减去调整后优势，正值表示缩小。ΔR² 优势采用同一分析内相对区域表征的差值，避免把协变量基线改善全部解释成 MD 与厚度重叠。比例仅描述点估计；CI 对优势的绝对变化做配对重抽样。部分信息重叠是相容解释，不是因果或中介比例结论。', '',
              '## 3 按判断标准得出的结论','',*conclusions,'',
              '完整比较如下。所有效应均是 ΔR²(X) − ΔR²(reference)，正值有利于 X；非劣效只与 −0.01 比较，没有 MAE 非劣效边界。CI 为 pointwise 95% bootstrap 区间，p_holm_34 控制整个 34 项比较族。criterion_passed 要求方差门槛、CI 下限越过相应边界及 Holm p<0.05。', '',table(contrasts),'',
              '## 4 异常或需要决定的问题','',table(boundaries),'',
              '- 下界是 10⁻⁶，上界是 10⁸；分方向给出命中率。命中上界表示更强正则化尚未充分探索，不能判断已经过度收缩；命中下界表示更小惩罚尚未充分探索。仍有边界问题时保留候选状态，不自动反复扩网格。',
              f'- 区域 profile 扩网格后内层最小 MSE 不增加，但主分析 OOF ΔR² 从 {old_profile.delta_r2:.5f} 变为 {new_profile.delta_r2:.5f}，MAE 从 {old_profile.mae:.5f} 变为 {new_profile.mae:.5f} 年。调参目标改善不保证外层泛化改善；未宣称这些新旧差异显著。',
              '- 固定 Holm 族为 2×(7 个区域均值对照 + 6 个区域 profile 对照 + 4 个非劣效)=34，包含厚度分析；未通过全部内外训练折 95% 方差门槛的 PCA 的校正输入 p=1，不缩小族。全 21 PC 只作恒等性控制。',
              '- 主分析 PCA-3 相对区域均值的 Holm p 约 0.048，接近 0.05；固定 10,000 次 bootstrap 的 Monte Carlo 误差会影响临界判断，不据此宣布最终选择，也不根据该值追加到显著为止。厚度调整后此比较未通过 Holm。',
              '- 即使通过全列非劣效，PCA-3 也只支持在容许损失下考虑更简约的表征；不能称为性能优于全列。CI 包含 0 不证明等效。',
              '- 若后续正式采用 PCA-3，必须单独完成 PC 得分上的规范模型校准；本次不启动该步骤。',
              '- Bootstrap CI 条件于当前 OOF 拟合，没有在每次 bootstrap 中重新训练。PLS/弹性网络与原始尺度 MD 敏感性仍未运行。',
              '- 全 196 人、P3/P4 并入 P1 的规则不变；保留 D0271/D0285，遵守固定队列决定。', '',
              '## 5 新增或修改的文件','',
              '- reports/review_and_rerun_record.md：问题记录、旧结果、重跑前固定的方案。',
              '- config_expanded.json、run_expanded_array.sbatch：固定网格和比较族、计算提交。',
              '- scripts/run_analysis.py、validate_outputs.py：可配置网格、内层 MSE 曲线、拆分与来源核对。',
              '- scripts/summarize_expanded.py：ΔR² 主要推断、双基线、Holm34、厚度优势变化、旧网格对照。',
              '- outputs/ridge_expanded/、outputs/summary_expanded/：独立的完整结果与元数据。',
              '- archive/narrow_grid_source/：原代码、配置和报告；旧数值输出保留在原目录。', '']
    (ROOT/'reports/step1_report_expanded.md').write_text('\n'.join(report))


if __name__=='__main__':
    summarize()
