"""PRE-NM STOP2: complete-task validation, original38/32 families and report."""
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests
from pre_common import *

ANALYSES=['primary','thickness_adjusted']


def read_stage(stage):
    frames=[];records=[]
    for trans in (['log','raw'] if stage=='spatial' else ['log']):
        for label in (SCALES if stage=='spatial' else ['patch'] if stage=='patch' else ['all_representations']):
            for repeat in range(20):
                path=ROOT/stage/trans/label/f'repeat_{repeat:02d}'
                m=json.loads((path/'run_metadata.json').read_text());assert m['status']=='complete' and m['config_hash']==digest(CONFIG)
                mode='addback' if stage=='addback' else 'main';c=cohort(mode)
                assert m['n_subjects']==len(c) and m['demographics_sha256']==digest(VAL/'task1/demographics.csv')
                d=pd.read_csv(path/'oof_predictions.csv');assert set(d.subject_id)==set(c.subject_id)
                assert d.repeat.eq(repeat).all() and d['transform'].eq(trans).all()
                for record in json.loads((path/'splits.json').read_text()):
                    tr,te,inner=splits(c,repeat,record['outer_fold']);expected=split_record(c,repeat,record['outer_fold'],tr,te,inner)
                    assert {k:v for k,v in record.items() if k!='analysis'}==expected
                frames.append(d);records.append(dict(path=str(path/'run_metadata.json'),sha256=digest(path/'run_metadata.json')))
    d=pd.concat(frames,ignore_index=True)
    keys=['analysis','transform','repeat','subject_id']
    assert not d.duplicated(keys+['representation']).any()
    for col in ['age','outer_fold','baseline_prediction']:assert d.groupby(keys)[col].nunique().eq(1).all(),col
    assert d.groupby(['analysis','transform','representation','subject_id']).repeat.nunique().eq(20).all()
    d['se']=(d.prediction-d.age)**2;d['base_se']=(d.baseline_prediction-d.age)**2;d['ae']=abs(d.prediction-d.age)
    return d,records


def stores_and_metrics(d,out):
    stores={};rows=[];subject_rows=[]
    for (analysis,trans),g in d.groupby(['analysis','transform']):
        s=g.groupby(['subject_id','representation'])[['age','se','base_se','ae']].mean();loss=s.se.unstack().sort_index()
        age=s.age.unstack().loc[loss.index].iloc[:,0].to_numpy();n=len(age)
        idx=np.random.default_rng(CFG['inference']['bootstrap_seed']).integers(0,n,size=(10000,n));v=np.var(age);vb=np.var(age[idx],axis=1)
        boot={name:loss[name].to_numpy()[idx].mean(1) for name in loss}
        stores[(analysis,trans)]=(loss,boot,v,vb)
        subject_rows.append(s.reset_index().assign(analysis=analysis,transform=trans))
        for name in loss:
            sub=s.xs(name,level='representation');base=sub.base_se.to_numpy();dr=(base[idx].mean(1)-boot[name])/vb
            pred=g[g.representation.eq(name)]
            r=[pearsonr(q.age,q.prediction).statistic for _,q in pred.groupby('repeat')]
            rows.append(dict(analysis=analysis,transform=trans,representation=name,n_subjects=n,delta_r2=(sub.base_se-sub.se).mean()/v,
                ci95_low=np.quantile(dr,.025),ci95_high=np.quantile(dr,.975),mae=sub.ae.mean(),pearson_r=np.mean(r),
                variance_gate_all_folds=bool(pred.variance_gate_passed.all()),
                fraction_alpha_final_boundary=pred.drop_duplicates(['repeat','outer_fold']).alpha_at_final_boundary.mean()))
    pd.concat(subject_rows).to_csv(out/'subject_mean_losses.csv',index=False)
    metrics=pd.DataFrame(rows);metrics.to_csv(out/'representation_metrics.csv',index=False)
    return stores,metrics


def comparison(store,name,reference,test='superiority',margin=0.):
    loss,boot,v,vb=store
    estimate=(loss[reference]-loss[name]).mean()/v;b=(boot[reference]-boot[name])/vb
    if test=='two_sided_difference':p=(1+np.count_nonzero(abs(b-estimate)>=abs(estimate)))/10001
    elif test=='equivalence':p=max((1+np.count_nonzero(b<=-.01))/10001,(1+np.count_nonzero(b>=.01))/10001)
    else:p=(1+np.count_nonzero(b<=margin))/10001
    return dict(representation=name,reference=reference,test=test,margin=margin,delta_r2_difference=estimate,
        ci95_low=np.quantile(b,.025),ci95_high=np.quantile(b,.975),ci90_low=np.quantile(b,.05),ci90_high=np.quantile(b,.95),
        bootstrap_se=np.std(b,ddof=1),p_raw=p)


def representation_family(stores,metrics,confirmatory=True):
    rows=[]
    for analysis in ANALYSES:
        store=stores[(analysis,'log')]
        for reference in ['R-reg-mean','R-reg-prof']:
            for name in NAMES:
                if name in [reference,'R-col-pca-full'] or (reference=='R-reg-prof' and name=='R-reg-mean'):continue
                rows.append(dict(analysis=analysis,transform='log',**comparison(store,name,reference)))
        for k in range(1,5):rows.append(dict(analysis=analysis,transform='log',**comparison(store,f'R-col-pca-{k}','R-col-full','noninferiority',-.01)))
    d=pd.DataFrame(rows);assert len(d)==38
    gate=metrics.set_index(['analysis','transform','representation']).variance_gate_all_folds
    d['eligible']=[gate.loc[(r.analysis,r.transform,r.representation)] for r in d.itertuples()]
    d['p_holm_input']=np.where(d.eligible,d.p_raw,1.)
    d['p_holm_38']=multipletests(d.p_holm_input,method='holm')[1] if confirmatory else np.nan
    d['criterion_passed']=d.eligible&(d.ci95_low>d.margin)&(d.p_holm_38<.05)
    return d


def table(d):
    return '\n'.join(['| '+' | '.join(d.columns)+' |','| '+' | '.join(['---']*len(d.columns))+' |']+['| '+' | '.join(f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |' for row in d.itertuples(index=False,name=None)])


def main():
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    rep,rm=read_stage('representations');sp,sm=read_stage('spatial');patch,pm=read_stage('patch');add,am=read_stage('addback')
    records=rm+sm+pm+am
    for stage,d in [('representations',rep),('spatial',sp),('patch',patch),('addback',add)]:
        (out/stage).mkdir(exist_ok=True);d.to_csv(out/stage/'all_oof_predictions.csv',index=False)
    rs,rmet=stores_and_metrics(rep,out/'representations');ss,smet=stores_and_metrics(sp,out/'spatial')
    ps,pmet=stores_and_metrics(patch,out/'patch');ads,amet=stores_and_metrics(add,out/'addback')
    rf=representation_family(rs,rmet);rf.to_csv(out/'representations/original_Holm38_comparisons.csv',index=False)
    af=representation_family(ads,amet,False);af.to_csv(out/'addback/descriptive_representation_comparisons.csv',index=False)
    # Exact common-control agreement across separately trained jobs.
    keys=['analysis','repeat','subject_id']
    for name,scale in [('R-reg-prof','DK'),('R-col-full','ico4')]:
        a=rep[rep.representation.eq(name)].set_index(keys).sort_index()
        b=sp[sp.representation.eq(scale)&sp['transform'].eq('log')].set_index(keys).sort_index()
        assert a.index.equals(b.index);np.testing.assert_allclose(a.prediction,b.prediction,atol=1e-5,rtol=0)
    wide=rep.pivot(index=keys,columns='representation',values='prediction');assert abs(wide['R-col-full']-wide['R-col-pca-full']).max()<1e-10
    exploratory=[]
    for mode,stores in [('main',rs),('addback',ads)]:
        for analysis in ANALYSES:
            for name in ['R-col-full','R-col-pca-3']:
                exploratory.append(dict(cohort=mode,analysis=analysis,**comparison(stores[(analysis,'log')],name,'R-col-mean')))
    pd.DataFrame(exploratory).to_csv(out/'exploratory_full_PCA3_minus_column_mean.csv',index=False)
    spatial=[];extra=[]
    for trans in ['log','raw']:
        for analysis in ANALYSES:
            store=ss[(analysis,trans)]
            for name in SCALES:
                if name=='ico4':continue
                spatial.append(dict(analysis=analysis,transform=trans,**comparison(store,name,'ico4','two_sided_difference')))
                if name=='ico5':spatial.append(dict(analysis=analysis,transform=trans,**comparison(store,name,'ico4','equivalence')))
            extra.append(dict(analysis=analysis,transform=trans,**comparison(store,'fsaverage','ico4','equivalence')))
    sf=pd.DataFrame(spatial);assert len(sf)==32
    sf['p_holm_32']=multipletests(sf.p_raw,method='holm')[1]
    sf['criterion_passed']=(sf.p_holm_32<.05)&np.where(sf.test.eq('equivalence'),(sf.ci90_low>-.01)&(sf.ci90_high<.01),(sf.ci95_low>0)|(sf.ci95_high<0))
    sf.to_csv(out/'spatial/original_Holm32_comparisons.csv',index=False)
    ex=pd.DataFrame(extra);ex['CI90_within_margin']=(ex.ci90_low>-.01)&(ex.ci90_high<.01)
    ex.to_csv(out/'spatial/new_full_fsaverage_TOST_descriptive.csv',index=False)
    supplement=[]
    for analysis in ANALYSES+['protocol_sensitivity']:
        store=ss[(analysis,'log')]
        for name in ['DK','Schaefer100','Schaefer200','Schaefer400']:
            supplement.append(dict(analysis=analysis,**comparison(store,name,'ico4')))
        # Merge patch and ico4 losses under the exact same subject order.
        a,ab,v,vb=ps[(analysis,'log')];b,bb,_,_=ss[(analysis,'log')];assert a.index.equals(b.index)
        combined=(pd.concat([a,b[['ico4']]],axis=1),dict(ab,ico4=bb['ico4']),v,vb)
        supplement.append(dict(analysis=analysis,**comparison(combined,'patch','ico4')))
    pd.DataFrame(supplement).to_csv(out/'supplementary_parcel_patch_vs_ico4_descriptive.csv',index=False)
    # Protocol adjustment is additional sensitivity, outside restored families.
    protocol=[]
    for name,reference in [('R-col-mean','R-reg-mean'),('R-col-full','R-reg-mean'),('R-col-pca-3','R-reg-mean'),('R-col-full','R-col-mean'),('R-col-pca-3','R-col-mean')]:
        protocol.append(comparison(rs[('protocol_sensitivity','log')],name,reference))
    pd.DataFrame(protocol).to_csv(out/'protocol_sensitivity_descriptive.csv',index=False)
    # Preserve source differences, without attributing joint changes causally.
    prior_rep=pd.read_csv(REPO/'analysis_results/representation_step1/outputs/summary_mixed_depth/mixed_depth_representation_metrics.csv')
    prior_sp=pd.read_csv(REPO/'analysis_results/spatial_scale_unified/outputs/summary/representation_metrics.csv').rename(columns={'md_transform':'transform','scale':'representation'})
    comparisons=[]
    for label,new,old in [('representations',rmet,prior_rep),('spatial',smet,prior_sp)]:
        on=['analysis','representation']+(['transform'] if label=='spatial' else [])
        merge=new.merge(old[on+['delta_r2','mae']],on=on,suffixes=('_new','_CN196'),how='inner')
        merge['change_delta_r2']=merge.delta_r2_new-merge.delta_r2_CN196;merge['change_MAE']=merge.mae_new-merge.mae_CN196
        merge['explanation']='N193 vs196: remove D0271/D0285/D0343; no protocol in primary; age-stratified folds; adaptive13-point alpha grid; MD/pooling definitions unchanged. Joint differences cannot be causally decomposed.'
        merge.to_csv(out/f'{label}_comparison_with_CN196.csv',index=False);comparisons.append(merge)
    readout=json.loads((VAL/'task2/run_metadata.json').read_text());assert readout['status']=='complete' and readout['config_hash']==digest(CONFIG)
    r9=pd.read_csv(ROOT/'r9_addback/R9_AB_HC3_main_and_addback.csv')
    cfg=digest(CONFIG);n=len(cohort())
    summary=[f'# PRE-NM STOP 2（D0343 待定；N={n}）','',
        f'任务2：五名P2、21深度均满足预设可忽略标准：{readout["all_depths_negligible"]}；未自动重处理全部P2。',
        f'任务3.1：恢复原38项家族，通过判据{int(rf.criterion_passed.sum())}/38。',
        f'任务3.2：恢复原32项家族，通过判据{int(sf.criterion_passed.sum())}/32；完整fsaverage TOST另列描述。',
        '加回两例的敏感性使用195名性别完整CN；任务10已取消。所有任务4–9b仍未启动。','',
        f'配置 SHA256 `{cfg}`；所有新任务使用同一配置。Pearson r为20次重复分别计算后取平均。CI均为pointwise percentile区间，固定OOF预测下按被试重采样。','',
        '## 任务2','',f'N=5；参考SD N=194；配置 `{cfg}`；输出 `task2/all_subject_depth_metrics.csv`。',
        f'失败的被试×深度数：{readout["failed_subject_depths"]}。详细逐被试、逐深度差值/相关/比值见CSV；版本源码结论见 `task2/source_review/GE_readout_comparison.md`。','',
        'D0165补充核查见 `task2/D0165_followup/D0165_FOLLOWUP_REPORT.md`：35–100%的14层原判定未通过；差异高度集中于少量下颞/颞极/眶额节点，与新旧掩膜支持变化重合。共同支持子集分析仅描述，不改写原判定；单例H1对比稳定性不代替全组年龄斜率。用户确认没有额外原始DICOM/GE头，读出时间物理真值仍无法确定；FSL一致缩放可抵消的条件与源码证据已单列。','',
        '## 任务3.1','',f'N={n}；配置 `{cfg}`；输出 `task3/summary/representations/representation_metrics.csv` 与 `original_Holm38_comparisons.csv`。',
        table(rmet[rmet.analysis.isin(ANALYSES)][['analysis','representation','delta_r2','ci95_low','ci95_high','mae','pearson_r','variance_gate_all_folds','fraction_alpha_final_boundary']]),'',
        table(rf[['analysis','representation','reference','test','delta_r2_difference','ci95_low','ci95_high','p_raw','p_holm_38','criterion_passed']]),'',
        '## 深度增量与加回敏感性','',f'N={n}/195；配置 `{cfg}`；输出 `task3/summary/exploratory_full_PCA3_minus_column_mean.csv`；加回其他比较见 `summary/addback/`。',
        table(pd.DataFrame(exploratory)), '',table(r9),'',
        '## 任务3.2与描述性补充','',f'N={n}；配置 `{cfg}`；输出 `summary/spatial/`、`supplementary_parcel_patch_vs_ico4_descriptive.csv`。',
        table(smet[smet.analysis.isin(ANALYSES)]), '',table(sf), '',table(ex),'',
        '## 与196人版本的差异来源','',
        f'N={n} vs196；配置 `{cfg}`；逐项新旧数值见 `representations_comparison_with_CN196.csv` 和 `spatial_comparison_with_CN196.csv`。',
        '人数变化、无效性别修正、协议移出主分析、年龄分层拆分、α自适应网格同时发生变化。不能把某项数值变化单独归因于人数或某一设置；旧单项诊断仅供背景，不冒充当前配置的因果分解。DK/Schaefer和patch的空间聚合方式不同于点采样，不能把差异单独解释为采样密度。',
        '任务3.1使用原单侧percentile尾概率；任务3.2差异检验使用原双侧bootstrap误差尾概率。原ico5等价检验保留在32项族；新增完整fsaverage TOST只作描述，未加入该族。',
        '若任务2不满足可忽略阈值，不重处理全部P2，也不据此修改当前判定；在STOP2等待用户决定。', '',
        '## STOP 2','',
        '已按用户要求停止。未启动局部厚度调整、MDE、配准扰动、其他图表重新计算或任何认知/诊断下游分析。等待用户确认后才能继续。','']
    (VAL/'STOP2_REPORT.md').write_text('\n'.join(summary))
    (ROOT/'run_metadata.json').write_text(json.dumps(metadata(n,stage='STOP2 ready',n_addback=len(cohort('addback')),source_sha256=digest(__file__),
        input_metadata=records,task2_metadata_sha256=digest(VAL/'task2/run_metadata.json'),all_nested_splits_validated=True,original38_and32_restored=True,STOP2_waiting_user=True),indent=2)+'\n')
    print('STOP2 report ready; no later tasks launched.')


if __name__=='__main__':main()
