"""Exploratory paired MD and thinning-direction thickness comparisons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from analysis_results.figure6_modeling import task6, v4z
from analysis_results.normative_pcan.clinical_Z import run_controls as rc
from analysis_results.normative_pcan.clinical_Z.run_limited_followup import aseg_values, QUAD, PROTO

BASE=Path(__file__).resolve().parent
ROOT=Path('/mnt/newStor/paros/paros_WORK/xintong')
OUT=BASE/'md_thickness_compare'
DRAWS=10_000
SEED=20261209

def thickness_scores(roster):
    cache=OUT/'thickness_z2.npy'
    if cache.exists():
        z=np.load(cache)
        if z.shape==(len(roster),4687): return z
    print('Computing thickness Z2 OOF/full-reference scores',flush=True)
    ref=v4z.cohort(False); target=task6.load(False,r7=True)
    nonref=roster.loc[~roster.diagnosis_at_scan.eq('Normal'),'subject_id']
    rows=target['targets'].set_index('subject_id').loc[nonref]
    mrow=pd.Index(target['targets'].subject_id).get_indexer(nonref)
    zref,znon=rc.score(ref['thick'][...,None],None,ref,rows,target['x_z'][mrow,:,3,None],None,ref['weights'])
    ids=list(ref['ids'][ref['older']])+list(nonref)
    order=pd.Index(ids).get_indexer(roster.subject_id)
    if (order<0).any(): raise RuntimeError('Thickness roster mismatch')
    z=np.r_[zref[ref['older'],:,0],znon[:,:,0]][order].astype(np.float32)
    np.save(cache,z)
    return z

def continuous_effect(x,y):
    xx=(x-x.mean())/x.std(ddof=0); yy=(y-y.mean())/y.std(ddof=0)
    fit=sm.OLS(yy,sm.add_constant(xx)).fit(cov_type='HC3')
    cooks=fit.get_influence().cooks_distance[0]
    keep=np.ones(len(x),bool);keep[np.argsort(cooks)[-5:]]=False
    return [float(fit.params[1]),*map(float,fit.conf_int()[1]),float(spearmanr(x,y).statistic),
            float(sm.OLS(yy[keep],sm.add_constant(xx[keep])).fit(cov_type='HC3').params[1])]

def ad_effect(y,dx):
    ad=dx=='AD';cn=dx=='Normal'
    fit=sm.OLS(y,sm.add_constant(ad.astype(float))).fit(cov_type='HC3')
    cooks=fit.get_influence().cooks_distance[0]
    keep=np.ones(len(y),bool);keep[np.argsort(cooks)[-5:]]=False
    later=float(y[keep&(dx=='AD')].mean()-y[keep&(dx=='Normal')].mean()) if (keep&ad).any() else np.nan
    return [float(y[ad].mean()-y[cn].mean()),*map(float,fit.conf_int()[1]),float(spearmanr(ad,y).statistic),later]

def main():
    OUT.mkdir(exist_ok=True)
    f=pd.read_csv(BASE/'participant_table.csv',dtype={'subject_id':str})
    f=f.loc[f.age_at_scan.between(28,78)].reset_index(drop=True)
    md=np.load(BASE/'z2_pcan.npy')
    th=thickness_scores(f)
    for k in [0,2]:f[f'MD_PC{k+1}_mean_Z']=np.nanmean(md[:,:,k],axis=1)
    f['thickness_mean_Z_thinning']=-np.nanmean(th,axis=1)
    f['thickness_Z_lt_minus2']=(np.isfinite(th)&(th< -2)).sum(1)/np.isfinite(th).sum(1)
    flow=pd.read_csv(ROOT/'result/cortical_trajectory_analysis/analysis_results/figure7/inputs/cohort_flow_coverage95_n313.csv',
                     dtype={'subject_id':str,'PTID_clean':str,'VISITNUM':str})
    q=pd.read_csv(ROOT/'data/ADRC_harmonized_metadata_QIAL_imaging_matches.csv',
                  dtype={'PTID_clean':str,'VISITNUM':str},low_memory=False)
    f=f.merge(flow[['subject_id','PTID_clean','VISITNUM']],on='subject_id',validate='one_to_one')
    f=f.merge(q,on=['PTID_clean','VISITNUM'],validate='one_to_one')
    f['BMI']=pd.to_numeric(f.BMI_corrected,errors='coerce').where(lambda x:x.between(10,100))
    f['AB_ratio']=(pd.to_numeric(f.AB42,errors='coerce')/pd.to_numeric(f.AB40,errors='coerce')).where(lambda x:np.isfinite(x)&(x>0))
    f['eTIV'],f['CSF_ratio']=zip(*[aseg_values(s) for s in f.subject_id])
    def motion(s):
        p=QUAD/s/'qc/quad/qc.json'
        return pd.to_numeric(json.loads(p.read_text()).get('qc_mot_rel'),errors='coerce') if p.exists() else np.nan
    f['eddy_motion']=f.subject_id.map(motion)
    f=f.merge(pd.read_csv(PROTO,dtype={'subject_id':str})[['subject_id','protocol']],on='subject_id',how='left',validate='one_to_one')
    rows=[];confrows=[];rng=np.random.default_rng(SEED)
    scenarios=[('BMI (CN)','BMI',['MD_PC1_mean_Z','MD_PC3_mean_Z']),
               ('Aβ42/40 (CN)','AB_ratio',['MD_PC1_mean_Z']),
               ('AD − CN',None,['MD_PC1_mean_Z','MD_PC3_mean_Z'])]
    thin=['thickness_mean_Z_thinning','thickness_Z_lt_minus2']
    for scenario,predictor,mdcols in scenarios:
        sel=f.diagnosis_at_scan.eq('Normal') if predictor else f.diagnosis_at_scan.isin(['Normal','AD'])
        if predictor:sel &= f[predictor].notna()
        d=f.loc[sel].reset_index(drop=True)
        if predictor=='AB_ratio' and len(d)<20:
            rows.append(dict(indicator=scenario,status='descriptive_only_n_below_20',n=len(d)));continue
        for m in mdcols:
            for t in thin:
                if predictor:
                    x=d[predictor].to_numpy(float); a=d[m].to_numpy(float);b=d[t].to_numpy(float)
                    ea=continuous_effect(x,a);eb=continuous_effect(x,b)
                    point=ea[0]-eb[0]; boot=np.empty(DRAWS)
                    for i in range(DRAWS):
                        ix=rng.integers(0,len(d),len(d))
                        xb=x[ix];ab=a[ix];bb=b[ix]
                        boot[i]=np.corrcoef(xb,ab)[0,1]-np.corrcoef(xb,bb)[0,1] if min(np.std(xb),np.std(ab),np.std(bb))>0 else np.nan
                    lo,hi=np.nanquantile(boot,[.025,.975])
                else:
                    dx=d.diagnosis_at_scan.to_numpy(); cn=dx=='Normal';ad=dx=='AD'
                    a=d[m].to_numpy(float);b=d[t].to_numpy(float)
                    a=(a-a[cn].mean())/a[cn].std(ddof=0);b=(b-b[cn].mean())/b[cn].std(ddof=0)
                    ea=ad_effect(a,dx);eb=ad_effect(b,dx);point=ea[0]-eb[0]
                    boot=np.empty(DRAWS);ii=np.flatnonzero(ad);jj=np.flatnonzero(cn)
                    for i in range(DRAWS):
                        ix=np.r_[rng.choice(ii,len(ii)),rng.choice(jj,len(jj))]
                        boot[i]=(a[ix][dx[ix]=='AD'].mean()-a[ix][dx[ix]=='Normal'].mean())-(b[ix][dx[ix]=='AD'].mean()-b[ix][dx[ix]=='Normal'].mean())
                    lo,hi=np.quantile(boot,[.025,.975])
                rows.append(dict(indicator=scenario,MD_measure=m,thickness_measure=t,n=len(d),
                    MD_effect=ea[0],MD_ci_low=ea[1],MD_ci_high=ea[2],MD_spearman=ea[3],MD_without_top5=ea[4],
                    thickness_effect=eb[0],thickness_ci_low=eb[1],thickness_ci_high=eb[2],
                    thickness_spearman=eb[3],thickness_without_top5=eb[4],
                    MD_minus_thickness=point,paired_boot_ci_low=lo,paired_boot_ci_high=hi,
                    status='exploratory_descriptive_AD_n_6' if not predictor else 'exploratory'))
                print(scenario,m,t,'done',flush=True)
        if predictor=='BMI':
            for ycol in mdcols+thin:
                for conf in ['eddy_motion','eTIV','CSF_ratio','protocol']:
                    tt=d.dropna(subset=[ycol,conf]).copy()
                    if conf=='protocol':tt=tt.loc[tt.protocol.isin(['P1','P2'])]
                    x=(tt.BMI-tt.BMI.mean())/tt.BMI.std(ddof=0)
                    y=(tt[ycol]-tt[ycol].mean())/tt[ycol].std(ddof=0)
                    X=pd.DataFrame({'BMI':x})
                    if conf=='protocol':X['P2']=(tt.protocol=='P2').astype(float)
                    else:
                        v=tt[conf];X[conf]=(v-v.mean())/v.std(ddof=0)
                    b0=sm.OLS(y,sm.add_constant(X[['BMI']])).fit(cov_type='HC3').params['BMI']
                    b1=sm.OLS(y,sm.add_constant(X)).fit(cov_type='HC3').params['BMI']
                    confrows.append(dict(indicator='BMI (CN)',measure=ycol,confounder=conf,n=len(tt),baseline_beta=b0,adjusted_beta=b1))
    pd.DataFrame(rows).to_csv(OUT/'side_by_side.csv',index=False)
    pd.DataFrame(confrows).to_csv(OUT/'bmi_confounder_points.csv',index=False)
    (OUT/'metadata.json').write_text(json.dumps({'status':'exploratory','Z2':'CN OOF; non-CN full 193-CN reference',
        'MD':'node PC1 and PC3 mean Z; Aβ42/40 uses PC1','thickness':'negative node mean Z for thinning direction; fraction node Z<-2',
        'effects':'continuous: standardized beta; AD-CN: CN-SD standardized mean difference','CI':'HC3; paired participant bootstrap 10000',
        'seed':SEED,'AD':'n=6 descriptive only','CSF_ratio':'FreeSurfer CSF+ventricle labels / eTIV','figures':'none'},indent=2))
    print('DONE',flush=True)

if __name__=='__main__':main()
