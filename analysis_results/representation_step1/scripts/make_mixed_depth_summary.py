"""Requested view: 21-depth models plus 20–80% contrast and OOF correlations."""
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from prepare_inputs import ROOT,digest
from summarize_depth2080 import table


def main():
    started=time.time()
    full=ROOT/'outputs/summary_expanded'
    middle=ROOT/'outputs/summary_depth2080'
    out=ROOT/'outputs/summary_mixed_depth';out.mkdir(parents=True,exist_ok=True)
    source_paths=[full/'representation_metrics.csv',middle/'representation_metrics.csv',full/'all_oof_predictions.csv']
    a,b,d=[pd.read_csv(p) for p in source_paths]
    a=a.assign(depth_range='0–100%',n_depths=21,source_summary='summary_expanded')
    b=b[b.representation.eq('R-contrast')].assign(depth_range='20–80%',n_depths=13,source_summary='summary_depth2080')
    combined=pd.concat([a,b],ignore_index=True)
    assert len(combined)==20 and combined.groupby('analysis').size().eq(10).all()
    combined.to_csv(out/'mixed_depth_representation_metrics.csv',index=False)
    draws=np.random.default_rng(20261202).integers(0,196,size=(10000,196))
    correlations=[];repeats=[];subject_rows=[]
    for analysis in ['primary','thickness_adjusted']:
        group=d[d.analysis.eq(analysis)&d.representation.isin(['R-col-pca-3','R-reg-prof'])]
        assert len(group)==20*196*2
        mean=group.groupby(['subject_id','representation']).agg(age=('age','first'),prediction=('prediction','mean')).reset_index()
        wide=mean.pivot(index='subject_id',columns='representation',values='prediction')
        age=mean.groupby('subject_id').age.first().loc[wide.index].to_numpy()
        assert len(wide)==196
        x,y=wide['R-col-pca-3'].to_numpy(),wide['R-reg-prof'].to_numpy()
        for name,first,second in [('pca3_vs_regional_profile_predictions',x,y),('pca3_prediction_vs_age',x,age),('regional_profile_prediction_vs_age',y,age)]:
            u,v=first[draws],second[draws]
            u=u-u.mean(axis=1,keepdims=True);v=v-v.mean(axis=1,keepdims=True)
            bootstrap=(u*v).sum(axis=1)/np.sqrt((u*u).sum(axis=1)*(v*v).sum(axis=1))
            correlations.append({'analysis':analysis,'comparison':name,'n_subjects':196,
                                 'prediction_aggregation':'mean of 20 repeated OOF predictions per subject',
                                 'pearson_r':float(pearsonr(first,second).statistic),
                                 'ci_low':float(np.quantile(bootstrap,.025)),'ci_high':float(np.quantile(bootstrap,.975))})
        for sid,one,two,actual in zip(wide.index,x,y,age):
            subject_rows.append({'analysis':analysis,'subject_id':sid,'age':actual,'pca3_mean_oof_prediction':one,'regional_profile_mean_oof_prediction':two})
        for repeat,g in group.groupby('repeat'):
            w=g.pivot(index='subject_id',columns='representation',values='prediction')
            ages=g.groupby('subject_id').age.first().loc[w.index]
            repeats.append({'analysis':analysis,'repeat':repeat,'n_subjects':196,
                            'prediction_pair_r':float(pearsonr(w['R-col-pca-3'],w['R-reg-prof']).statistic),
                            'pca3_age_r':float(pearsonr(w['R-col-pca-3'],ages).statistic),
                            'regional_profile_age_r':float(pearsonr(w['R-reg-prof'],ages).statistic)})
    correlations=pd.DataFrame(correlations);repeat_r=pd.DataFrame(repeats)
    correlations.to_csv(out/'oof_pearson_correlations.csv',index=False)
    repeat_r.to_csv(out/'oof_pearson_by_repeat.csv',index=False)
    pd.DataFrame(subject_rows).to_csv(out/'subject_mean_oof_predictions.csv',index=False)
    columns=['representation','depth_range','features','delta_r2','delta_r2_ci_low','delta_r2_ci_high','mae','variance_gate_all_folds']
    report=['# 完整深度表征与中间深度 contrast 的并列表','',
            '按请求重新整理既有年龄预测结果：R-contrast 使用 20–80%，其他表征使用完整 0–100% 的 21 深度。固定 Figure 5 CN196，原嵌套 Ridge 的 29 点扩展 α 网格结果；不改成 alpha0，不重新训练，不覆盖原分析。','',
            '## 主分析','',table(combined[combined.analysis.eq('primary')][columns]),'',
            'R-contrast 为每个 ico4 节点的 mean(log MD[4–7]) − mean(log MD[13–16])，两块端点均包含。所有其他均值、profile 和 PCA 都来自 21 深度模型。','',
            'PCA-1 与 PCA-2 在完整 21 深度下未通过全部训练折的 95% 方差门槛，仅描述；此前 13 深度 PCA-2 通过门槛的结论不能直接沿用。','',
            '## PCA3 与区域 profile 的相关性','',table(correlations[correlations.analysis.eq('primary')]),'',
            '两模型均使用完整 21 深度。主相关性先对每位被试的 20 次 OOF 预测取平均，再对 196 位被试计算 Pearson r；CI 是按被试 bootstrap 10,000 次，未把 3,920 个重复预测当独立样本。另保存每次重复分别计算的 r，以显示拆分稳定性。','',
            'r 只描述预测的一致性或与年龄的相关，不是模型优劣检验。表中 ΔR² 沿用原分析按重复 OOF 损失汇总的定义，不按这里的 r² 换算。','',
            '## 厚度敏感性','',table(combined[combined.analysis.eq('thickness_adjusted')][columns]),'',
            table(correlations[correlations.analysis.eq('thickness_adjusted')]),'',
            '## 范围与来源','',
            '这是请求的混合深度并列视图，不将旧全深度 Holm34 或全中间深度 Holm38 的 p 值移植为新混合比较族的检验结果。没有新增优越性或非劣效声明。',
            '完整深度来源为 outputs/summary_expanded/；contrast 来源为 outputs/summary_depth2080/。原清洗及缺失结构均保持。','',
            '本目录保存两种分析的完整指标、相关性及 CI、每次重复 r、196 人平均 OOF 预测和输入 SHA256。','']
    (ROOT/'reports/step1_mixed_depth_summary.md').write_text('\n'.join(report))
    metadata={'status':'complete','view_only':True,'retraining':False,'new_hypothesis_tests':False,
              'source_sha256':digest(__file__),'input_sha256':{str(p):digest(p) for p in source_paths},
              'bootstrap_seed':20261202,'bootstrap_repetitions':10000,'unit':'subject',
              'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},
              'elapsed_seconds':time.time()-started}
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(correlations[correlations.analysis.eq('primary')].to_string(index=False))


if __name__=='__main__':main()
