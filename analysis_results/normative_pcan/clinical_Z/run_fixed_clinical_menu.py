"""Run the fixed Z2 clinical menu at node and DK scales; tables only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata, spearmanr

BASE = Path(__file__).resolve().parent
ROOT = Path('/mnt/newStor/paros/paros_WORK/xintong')
OUT = BASE / 'fixed_clinical_menu'
DRAW = 10_000
SEED = 20261209


def make_measures(z, labels):
    result = {}
    for scale, a in [('node', z), ('DK', np.stack([np.nanmean(z[:, labels == r, :], axis=1) for r in sorted(set(labels)-{''})], axis=1))]:
        if scale == 'DK' and a.shape[1] != 68: raise RuntimeError('Expected 68 DK regions')
        groups = [('all_PC', a)] + [(f'PC{k+1}', a[:, :, k:k+1]) for k in range(3)]
        for pc, v in groups:
            finite = np.isfinite(v)
            denom = finite.sum((1,2))
            for direction, hit in [('two_sided', np.abs(v)>2), ('positive', v>2), ('negative', v< -2)]:
                result[f'{scale}_{pc}_{direction}'] = (finite & hit).sum((1,2))/denom
            if pc != 'all_PC': result[f'{scale}_{pc}_mean_Z'] = np.nanmean(v,axis=(1,2))
    return result


def auc(pos, neg):
    values = np.r_[pos,neg]
    ranks = rankdata(values, method='average')
    n = len(pos)
    return (ranks[:n].sum()-n*(n+1)/2)/(n*len(neg))


def group_tables(frame, keys, controls):
    g = frame.loc[frame.cohort_G].reset_index(drop=True)
    names = keys + list(controls)
    groups = {x: np.flatnonzero(g.diagnosis_at_scan.eq(x)) for x in ['Normal','MCI','AD']}
    for x,n in [('Normal',156),('MCI',15),('AD',6)]:
        if len(groups[x]) != n: raise RuntimeError(f'{x} count changed')
    values = g[names].to_numpy(float)
    rng = np.random.default_rng(SEED)
    rows=[]
    for diagnosis in ['MCI','AD']:
        i,j=groups[diagnosis],groups['Normal']
        point_diff=values[i].mean(0)-values[j].mean(0)
        point_auc=np.array([auc(values[i,k],values[j,k]) for k in range(len(names))])
        boots_diff=np.empty((DRAW,len(names)))
        boots_auc=np.empty((DRAW,len(names)))
        for b in range(DRAW):
            ii=rng.choice(i,len(i)); jj=rng.choice(j,len(j))
            boots_diff[b]=values[ii].mean(0)-values[jj].mean(0)
            boots_auc[b]=[auc(values[ii,k],values[jj,k]) for k in range(len(names))]
            if (b+1)%2000==0: print(f'bootstrap {diagnosis} {b+1}/{DRAW}',flush=True)
        for k,name in enumerate(keys):
            for metric,point,boot in [('mean_difference',point_diff,boots_diff),('AUC',point_auc,boots_auc)]:
                lo,hi=np.quantile(boot[:,k],[.025,.975])
                rows.append(dict(indicator=name,group=f'{diagnosis} − CN',metric=metric,effect=point[k],ci_low=lo,ci_high=hi,
                                 n=f'{len(i)} vs {len(j)}',status='descriptive_only_n_below_10' if len(i)<10 else 'exploratory'))
            for control in controls:
                c=names.index(control); boot=boots_auc[:,k]-boots_auc[:,c]
                lo,hi=np.quantile(boot,[.025,.975])
                rows.append(dict(indicator=name,group=f'{diagnosis} − CN',metric=f'paired_AUC_difference_vs_{control}',
                                 effect=point_auc[k]-point_auc[c],ci_low=lo,ci_high=hi,n=f'{len(i)} vs {len(j)}',
                                 status='descriptive_only_n_below_10' if len(i)<10 else 'exploratory'))
    return pd.DataFrame(rows)


def clinical_table(frame, keys):
    specs=[('APOE ε4 carriage','APOE4_carriage','CN','binary'),('Systolic BP','BPSYS_AVG','CN','continuous'),
           ('Diastolic BP','BPDIA_AVG','CN','continuous'),('Diabetes','DIABETES','CN','diabetes'),
           ('BMI','BMI_corrected','CN','continuous'),('Global cognition','Global_Cognition_Composite','all','continuous'),
           ('Memory composite','Memory_Composite','all','continuous'),('GFAP','GFAP','all','positive'),
           ('p-tau181','PTAU181','all','positive'),('NfL','NFL','all','positive'),('Aβ42/40','AB42_AB40','all','positive')]
    rows=[]; influence=[]
    for label,col,scope,kind in specs:
        x=pd.to_numeric(frame[col],errors='coerce')
        if kind=='positive': x=x.where(np.isfinite(x)&(x>0))
        if kind=='binary': x=x.where(x.isin([0,1]))
        if kind=='diabetes': x=x.map({0:0,1:1,2:1})
        if col=='BMI_corrected': x=x.where(x.between(10,100))
        if col=='BPSYS_AVG': x=x.where(x.between(70,230))
        if col=='BPDIA_AVG': x=x.where(x.between(30,140))
        sample=frame.diagnosis_at_scan.eq('Normal') if scope=='CN' else pd.Series(True,index=frame.index)
        idx=np.flatnonzero(sample & x.notna())
        xx=x.iloc[idx].to_numpy(float)
        binary=kind in ['binary','diabetes']
        valid=len(idx)>=10 and len(np.unique(xx))>1 and (not binary or min((xx==0).sum(),(xx==1).sum())>=10)
        if not binary and valid: xx=(xx-xx.mean())/xx.std(ddof=0)
        for key in keys:
            row=dict(indicator=label,group=scope,measure=key,n=len(idx),effect=np.nan,ci_low=np.nan,ci_high=np.nan,
                     spearman_rho=np.nan,beta_without_top5_cooks=np.nan,status='exploratory' if valid else 'descriptive_only_insufficient_data',
                     unit='burden difference, 1 vs 0' if binary else 'standardized beta (SD outcome per SD indicator)')
            if valid:
                yy=frame[key].iloc[idx].to_numpy(float)
                ok=np.isfinite(yy)
                xx1=xx[ok]; yy=yy[ok]; ids=frame.subject_id.iloc[idx].to_numpy()[ok]
                if len(yy)<10 or np.std(yy)==0:
                    row['status']='descriptive_only_insufficient_data'
                else:
                    ysd=yy.std(ddof=0)
                    target=yy if binary else (yy-yy.mean())/ysd
                    fit=sm.OLS(target,sm.add_constant(xx1)).fit(cov_type='HC3')
                    row['n']=len(yy); row['effect']=float(fit.params[1]);row['ci_low'],row['ci_high']=map(float,fit.conf_int()[1])
                    if not binary:
                        row['spearman_rho']=float(spearmanr(xx1,yy).statistic)
                        cooks=fit.get_influence().cooks_distance[0]
                        top=np.argsort(cooks)[-5:][::-1]
                        keep=np.ones(len(yy),bool);keep[top]=False
                        row['beta_without_top5_cooks']=float(sm.OLS(target[keep],sm.add_constant(xx1[keep])).fit(cov_type='HC3').params[1])
                        for r in top: influence.append(dict(indicator=label,measure=key,subject_id=ids[r],cooks_distance=float(cooks[r])))
            rows.append(row)
        print('clinical',label,len(idx),flush=True)
    rows.append(dict(indicator='CDR',group='all',measure='all',n=0,status='source_column_absent'))
    return pd.DataFrame(rows),pd.DataFrame(influence)


def main():
    OUT.mkdir(exist_ok=True)
    frame=pd.read_csv(BASE/'participant_table.csv',dtype={'subject_id':str})
    frame=frame.loc[frame.age_at_scan.between(28,78)].reset_index(drop=True)
    z=np.load(BASE/'z2_pcan.npy')
    if z.shape!=(len(frame),4687,3): raise RuntimeError('Z2 shape mismatch')
    pos=pd.read_csv(ROOT/'code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task6_r7/z_layer/positions.csv')
    nodes=pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    label=(nodes.hemisphere.astype(str)+'_'+nodes.dk_label_name.astype(str)).to_numpy()
    label[nodes.dk_label_name.astype(str).isin(['unknown','corpuscallosum','nan','']).to_numpy()]=''
    if len(label)!=z.shape[1]: raise RuntimeError('Node alignment mismatch')
    measures=make_measures(z,label)
    for name,value in measures.items(): frame[name]=value
    flow=pd.read_csv(ROOT/'result/cortical_trajectory_analysis/analysis_results/figure7/inputs/cohort_flow_coverage95_n313.csv',
                     dtype={'subject_id':str,'PTID_clean':str,'VISITNUM':str})
    clinical=pd.read_csv(ROOT/'data/ADRC_harmonized_metadata_QIAL_imaging_matches.csv',
                         dtype={'PTID_clean':str,'VISITNUM':str},low_memory=False)
    frame=frame.merge(flow[['subject_id','PTID_clean','VISITNUM']],on='subject_id',validate='one_to_one')
    frame=frame.merge(clinical,on=['PTID_clean','VISITNUM'],validate='one_to_one')
    if len(frame)!=217: raise RuntimeError('Cohort mismatch')
    frame['AB42_AB40']=pd.to_numeric(frame.AB42,errors='coerce')/pd.to_numeric(frame.AB40,errors='coerce')
    ctrl=pd.read_csv(BASE/'controls/participant_table_with_controls.csv',dtype={'subject_id':str})
    controls=['region_burden','thickness_burden']
    frame=frame.merge(ctrl[['subject_id']+controls],on='subject_id',validate='one_to_one')
    keys=list(measures)
    group_tables(frame,keys,controls).to_csv(OUT/'group_auc.csv',index=False)
    print('group and AUC DONE',flush=True)
    assoc,cooks=clinical_table(frame,keys)
    assoc.to_csv(OUT/'clinical_associations.csv',index=False)
    cooks.to_csv(OUT/'top5_cooks.csv',index=False)
    (OUT/'metadata.json').write_text(json.dumps({'score':'Z2; CN OOF; other full 193-CN model','age_range':[28,78],
      'measures':keys,'DK_rule':'mean node Z within each of 68 DK regions, then fixed ±2 threshold; no restandardization',
      'draws':DRAW,'seed':SEED,'group_bootstrap':'stratified by diagnosis','association':'unadjusted OLS HC3; standardized beta for continuous; CI only',
      'CDR':'column absent','figures':'none'},indent=2))
    print('DONE',flush=True)

if __name__=='__main__': main()
