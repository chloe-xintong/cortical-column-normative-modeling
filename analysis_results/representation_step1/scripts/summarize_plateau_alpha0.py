"""Descriptive plateau diagnostics and paired alpha0 OOF performance controls."""
import json
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_inputs import ROOT,digest
from run_depth2080 import NAMES
from run_plateau_alpha0 import CONFIG

MODES=['selected','floor','alpha0']


def table(frame):
    def cell(value):
        if isinstance(value,(float,np.floating)):
            if not np.isfinite(value):return 'NA'
            return f'{value:.3e}' if value!=0 and abs(value)<1e-4 else f'{value:.6g}'
        return str(value).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def main():
    started=time.time();source=ROOT/'outputs/ridge_plateau_alpha0';out=ROOT/'outputs/summary_plateau_alpha0'
    out.mkdir(parents=True,exist_ok=True)
    frames={stem:pd.concat([pd.read_csv(source/f'{stem}_repeat_{r:02d}.csv') for r in range(20)],ignore_index=True)
            for stem in ['fit_diagnostics','oof','inner_pooled','low_alpha_curves']}
    fit,data,pool=frames['fit_diagnostics'],frames['oof'],frames['inner_pooled']
    assert len(fit)==12000 and len(data)==78400 and len(pool)==2000
    assert not data.duplicated(['analysis','repeat','representation','subject_id']).any()
    for stem,frame in frames.items():frame.to_csv(out/f'all_{stem}.csv',index=False)
    fit['phase']=np.where(fit.inner_fold.eq(-1),'outer_test','inner_validation')
    allfit=fit.groupby(['analysis','representation','phase']).agg(
        n_fits=('rank','size'),low_band_plateau_fraction=('low_band_plateau','mean'),
        zero_matches_floor_fraction=('zero_matches_floor','mean'),
        rank_stability_fraction=('rank_stable_0p1_to_100x','mean'),
        max_relative_mse_range=('low_band_mse_relative_range','max'),
        max_band_prediction_difference_years=('low_band_prediction_max_difference','max'),
        max_zero_floor_prediction_difference_years=('zero_vs_floor_prediction_max_difference','max'),
        minimum_rank=('rank','min'),maximum_rank=('rank','max')).reset_index()
    allfit.to_csv(out/'plateau_all_fits_summary.csv',index=False)
    folds=data.drop_duplicates(['analysis','repeat','outer_fold','representation']).copy()
    folds['floor_selected']=np.isclose(folds.selected_alpha,1e-6,rtol=1e-12,atol=0)
    selection=folds.groupby(['analysis','representation']).floor_selected.mean()
    pooled=pool.groupby(['analysis','representation']).agg(
        n_outer_folds=('outer_fold','size'),pooled_plateau_fraction=('pooled_low_band_plateau','mean'),
        alpha0_competitive_fraction=('alpha0_competitive_with_original_optimum','mean'),
        worst_alpha0_relative_gap_to_best=('alpha0_minus_best_relative_mse','max'),
        max_inner_zero_floor_prediction_difference_years=('max_inner_zero_floor_prediction_difference','max')).reset_index()
    pooled['original_floor_selected_fraction']=[selection.loc[(a,n)] for a,n in zip(pooled.analysis,pooled.representation)]
    pooled.to_csv(out/'pooled_inner_plateau_and_optimum.csv',index=False)
    data['base_se']=(data.baseline_prediction-data.age)**2
    for mode in MODES:
        data[f'{mode}_se']=(data[f'{mode}_prediction']-data.age)**2
        data[f'{mode}_ae']=abs(data[f'{mode}_prediction']-data.age)
    repeated=[]
    for (analysis,repeat,name),g in data.groupby(['analysis','repeat','representation']):
        variance=np.var(g.age)
        for mode in MODES:
            repeated.append({'analysis':analysis,'repeat':repeat,'representation':name,'mode':mode,
                             'delta_r2':(g.base_se-g[f'{mode}_se']).mean()/variance,'mae':g[f'{mode}_ae'].mean()})
    repeated=pd.DataFrame(repeated);repeated.to_csv(out/'repeat_metrics.csv',index=False)
    samples=np.random.default_rng(20261202).integers(0,196,size=(10000,196))
    metrics=[];paired=[]
    for analysis in ['primary','thickness_adjusted']:
        part=data[data.analysis.eq(analysis)]
        cols=['age','base_se']+[f'{m}_{loss}' for m in MODES for loss in ['se','ae']]
        subject=part.groupby(['subject_id','representation'])[cols].mean()
        age=subject.xs('R-reg-mean',level='representation').age.to_numpy()
        variance,vboot=np.var(age),np.var(age[samples],axis=1)
        for name in NAMES:
            s=subject.xs(name,level='representation')
            boot={col:s[col].to_numpy()[samples].mean(axis=1) for col in cols if col!='age'}
            for mode in MODES:
                dr=(boot['base_se']-boot[f'{mode}_se'])/vboot
                r=repeated[repeated.analysis.eq(analysis)&repeated.representation.eq(name)&repeated['mode'].eq(mode)]
                metrics.append({'analysis':analysis,'representation':name,'mode':mode,
                                'delta_r2':(s.base_se-s[f'{mode}_se']).mean()/variance,
                                'delta_r2_ci_low':np.quantile(dr,.025),'delta_r2_ci_high':np.quantile(dr,.975),
                                'delta_r2_repeat_sd':r.delta_r2.std(),'mae':s[f'{mode}_ae'].mean(),
                                'mae_ci_low':np.quantile(boot[f'{mode}_ae'],.025),'mae_ci_high':np.quantile(boot[f'{mode}_ae'],.975),
                                'mae_repeat_sd':r.mae.std()})
            for reference in ['selected','floor']:
                dr=(boot[f'{reference}_se']-boot['alpha0_se'])/vboot
                dm=boot['alpha0_ae']-boot[f'{reference}_ae']
                predictions=part[part.representation.eq(name)]
                difference=predictions.alpha0_prediction-predictions[f'{reference}_prediction']
                paired.append({'analysis':analysis,'representation':name,'reference':reference,
                               'delta_r2_alpha0_minus_reference':(s[f'{reference}_se']-s.alpha0_se).mean()/variance,
                               'delta_r2_difference_ci_low':np.quantile(dr,.025),'delta_r2_difference_ci_high':np.quantile(dr,.975),
                               'mae_alpha0_minus_reference':(s.alpha0_ae-s[f'{reference}_ae']).mean(),
                               'mae_difference_ci_low':np.quantile(dm,.025),'mae_difference_ci_high':np.quantile(dm,.975),
                               'max_prediction_difference_years':float(abs(difference).max()),
                               'prediction_rmse_difference_years':float(np.sqrt(np.mean(difference**2)))})
    metrics=pd.DataFrame(metrics);paired=pd.DataFrame(paired)
    metrics.to_csv(out/'oof_metrics_all_controls.csv',index=False)
    paired.to_csv(out/'paired_alpha0_vs_reference.csv',index=False)
    plot_curves(frames['low_alpha_curves'],out)
    write_report(pooled,allfit,metrics,paired,data,out)
    meta={'status':'complete','config_sha256':digest(CONFIG),'source_sha256':digest(__file__),
          'input_sha256':{str(source/f'{stem}_repeat_{r:02d}.csv'):digest(source/f'{stem}_repeat_{r:02d}.csv') for stem in frames for r in range(20)},
          'bootstrap_seed':20261202,'bootstrap_resamples':10000,'hypothesis_testing':'none; descriptive diagnostic controls',
          'git_hash':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},
          'elapsed_seconds':time.time()-started}
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (source/'run_metadata.json').write_text(json.dumps({'status':'complete','repeats':20,'config_sha256':digest(CONFIG),
        'metadata_files':[str(source/f'run_metadata_repeat_{r:02d}.json') for r in range(20)]},indent=2)+'\n')


def plot_curves(curves,out):
    inner=curves[curves.inner_fold.ge(0)]
    fig,axes=plt.subplots(2,5,figsize=(17,7),sharex=True)
    for axis,name in zip(axes.ravel(),NAMES):
        for analysis,color in [('primary','#226c9d'),('thickness_adjusted','#b45935')]:
            d=inner[inner.representation.eq(name)&inner.analysis.eq(analysis)]
            pivot=d.pivot(index=['repeat','outer_fold','inner_fold'],columns='alpha',values='mse')
            relative=(pivot.div(pivot[1e-6],axis=0)-1)*1e6
            positive=relative.columns[relative.columns>0]
            axis.plot(positive,relative[positive].median(),color=color,label=analysis)
            axis.fill_between(positive,relative[positive].min(),relative[positive].max(),color=color,alpha=.12)
        axis.set_xscale('log');axis.set_title(name);axis.axhline(0,color='gray',lw=.6)
        axis.set_xlabel('alpha');axis.set_ylabel('MSE change vs 1e-6 (ppm)')
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Lines: median of 500 inner-validation fits; shading: min–max, not CI. Independent y scales.',fontsize=10)
    fig.tight_layout(rect=[0,0,1,.96])
    fig.savefig(out/'all_fold_low_alpha_curves.png',dpi=180);fig.savefig(out/'all_fold_low_alpha_curves.pdf');plt.close(fig)


def write_report(pool,allfit,metrics,paired,data,out):
    comparison=paired[paired.reference.eq('selected')]
    rows=[]
    for (analysis,name),d in metrics.groupby(['analysis','representation']):
        original=d[d['mode'].eq('selected')].iloc[0];zero=d[d['mode'].eq('alpha0')].iloc[0]
        diff=comparison[comparison.analysis.eq(analysis)&comparison.representation.eq(name)].iloc[0]
        rows.append({'analysis':analysis,'representation':name,'selected_delta_r2':original.delta_r2,
                     'alpha0_delta_r2':zero.delta_r2,'delta_r2_difference':diff.delta_r2_alpha0_minus_reference,
                     'difference_ci_low':diff.delta_r2_difference_ci_low,'difference_ci_high':diff.delta_r2_difference_ci_high,
                     'selected_mae':original.mae,'alpha0_mae':zero.mae,
                     'mae_difference':diff.mae_alpha0_minus_reference})
    compact=pd.DataFrame(rows)
    conclusions=[]
    for analysis in ['primary','thickness_adjusted']:
        s=pool[pool.analysis.eq(analysis)]
        competitive=s[s.alpha0_competitive_fraction.eq(1)].representation.tolist()
        plateau=s[s.pooled_plateau_fraction.eq(1)].representation.tolist()
        conclusions += [f'- {analysis}：100/100 个外层的内层汇总均满足低 α 平台的表征：{plateau}。',
                        f'  α=0 内层 MSE 在全部外层均不超过原最优值的 1+10⁻⁶ 倍的表征：{competitive}。两条条件分别判断，不能混为一谈。']
    stable=bool(allfit.rank_stability_fraction.eq(1).all())
    main=comparison[comparison.analysis.eq('primary')]
    column_names=[name for name in NAMES if name not in ['R-reg-mean','R-reg-prof']]
    column_max=allfit[allfit.representation.isin(column_names)].max_zero_floor_prediction_difference_years.max()
    practical=[f'- 全部列表征、所有内外层及厚度设定中，alpha0 与固定下界的最大预测差为 {column_max:.3e} 年。对原本选中下界的这些模型，下界已经近似零惩罚极限，没有必要仅为消除端点命中继续向下扩网格。',
               '- 低 α 平台不等于整个网格的最优值必须为 0。对部分列均值、contrast 和厚度调整折，更大 α 的内层 MSE 仍更低；保留原嵌套选择，不按外层结果将所有模型替换为 alpha0。']
    for name in ['R-reg-mean','R-reg-prof']:
        r=main[main.representation.eq(name)].iloc[0]
        practical.append(f'- 主分析 {name} 固定 alpha0 相对原调参模型的 ΔR² 变化为 {r.delta_r2_alpha0_minus_reference:.6f}，MAE 变化为 {r.mae_alpha0_minus_reference:.6f} 年；区域表征的正则化不可因其他表征的平台结果而取消。')
    report=['# 全部折的低 alpha 平台检查与最小范数对照','',
            '本次为诊断性对照，保留原 20–80% 深度、196 人、10 个表征及全部拆分。原 Ridge 主分析和 Holm38 推断不改写，不根据测试结果重新选择 α 或表征。','',
            '## 1 做了什么',
            '- 检查 20 次重复、两个协变量设定；每个设定、每个表征覆盖 100 次外层和 500 次内层拟合，共 12,000 个拟合诊断。',
            '- 低 α 区间固定为 10⁻⁶–10⁻³ 的 7 个值，逐折比较 MSE 与预测变化。',
            '- α=0 使用协变量正交补内的 Moore–Penrose 伪逆，不在正 α 公式中除以 0。',
            '- 伪逆截断为 n_train×机器精度×最大特征值，另检查 0.1、10、100 倍截断时的秩。',
            '- 用直接特征设计的 SVD 最小范数解独立验证；所有控制重复 OOF 并按被试配对 bootstrap 10,000 次。','',
            '## 2 全部折平台结果','',table(pool),'',table(allfit),'',
            '平台标签要求低 α 区域 MSE 相对变化 ≤10⁻⁶，且相对 α=10⁻⁶ 的最大预测差 ≤0.001 年。α=0 与下界的接近也用相同数值诊断阈值。这些是重跑前固定的实用数值阈值，不是新的统计非劣效边界。完整连续差值均保留。', '',
            '图 all_fold_low_alpha_curves.png 的线为每种协变量设定下 500 个内层拟合的中位数，阴影为最小至最大范围，不是 CI；各子图纵轴独立，MSE 相对变化以 ppm（10⁻⁶）为单位。alpha0 不放在对数坐标轴上，另在对照表报告。','',
            '## 3 样本外表现对照','',table(compact),'',
            'selected 是原内层 29 点网格选出的 Ridge，floor 固定 α=10⁻⁶，alpha0 固定最小范数控制。ΔR² 差值为 alpha0−reference，正值有利于 alpha0；MAE 差值也是 alpha0−reference，负值有利于 alpha0。CI 为被试 bootstrap，重复 SD 单独保存在 oof_metrics_all_controls.csv，不是 CI。', '',
            '全部三组指标及各自 CI、SD 见 oof_metrics_all_controls.csv；alpha0 对 selected 和 floor 的配对差值及 CI、最大预测差、预测差 RMSE 见 paired_alpha0_vs_reference.csv。极小数值差在 Markdown 四舍五入后可能显示为 0，应以 CSV 的完整精度为准。','',
            '## 4 判断与限制','',*conclusions,'',
            *practical,'',
            f'- 全部拟合的伪逆秩在截断倍率 0.1–100 范围均稳定：{stable}。独立直接 SVD 的预测误差与秩核对见 outputs/cohort_audit/alpha0_direct_svd_reference.json。',
            f'- 原 selected OOF 预测重现最大误差为 {data.reproduction_max_error.max():.3e} 年。',
            '- 只有低 α 平台、alpha0 接近 floor、alpha0 内层表现与原最优值接近且秩稳定同时成立，才支持无需继续机械向下扩网格。仅有低 α 平台不足以把某个表征改成 alpha0。',
            '- 数值平台不证明模型没有过拟合，也不证明表征间等效；近零高维模型对应标准化残差特征上的最小范数解。',
            '- 这是按当前数据做的诊断性敏感性分析，没有新增显著性检验，也没有修改原 Holm38 族；没有实施 1-SE 规则。',
            '- 继承原清洗/缺失结构、13 个深度、协变量和 PCA；bootstrap 条件于 OOF 拟合，没有每次重新训练。','',
            '## 5 输出','',
            '- config_plateau_alpha0.json、run_plateau_alpha0_array.sbatch：事先固定的数值阈值和计算配置。',
            '- scripts/run_plateau_alpha0.py、test_plateau_alpha0.py、validate_plateau_alpha0.py、summarize_plateau_alpha0.py。',
            '- outputs/ridge_plateau_alpha0/：每折诊断、低 α 曲线、固定 alpha0/floor/selected OOF、来源及输入 SHA256。',
            '- outputs/summary_plateau_alpha0/：全部连续差值、平台比例、秩、bootstrap 指标、重复 SD、配对 CI 和图。',
            '- reports/ridge_plateau_alpha0_report.md：本报告。','']
    (ROOT/'reports/ridge_plateau_alpha0_report.md').write_text('\n'.join(report))


if __name__=='__main__':main()
