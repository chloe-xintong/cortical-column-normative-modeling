"""Requested limited follow-up: BMI confounders and CN-only CSF biomarkers."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from analysis_results.normative_pcan.clinical_Z.run_fixed_clinical_menu import BASE, ROOT, OUT as MENU, make_measures

OUT=BASE/'limited_followup'
ASEG=ROOT/'data/processed/t1_freesurfer'
QUAD=ROOT/'results/qc/eddy_qc_rerun'
PROTO=BASE.parents[1]/'figure6_modeling/outputs/pre_fig7_checks/dwi_protocol_by_participant.csv'
CSF_IDS={4,5,14,15,24,43,44,72}


def aseg_values(sid):
    p=ASEG/sid/'stats/aseg.stats'
    if not p.exists(): return np.nan,np.nan
    etiv=np.nan; csf=0.
    for line in p.read_text().splitlines():
        if line.startswith('# Measure EstimatedTotalIntraCranialVol'):
            etiv=float(line.split(',')[3])
        elif line and not line.startswith('#'):
            parts=line.split()
            if len(parts)>3 and parts[0].isdigit() and int(parts[1]) in CSF_IDS:
                csf+=float(parts[3])
    return etiv, csf/etiv if np.isfinite(etiv) and etiv>0 else np.nan


def fit(t, outcome, confounder=None):
    x=(t.BMI_corrected-t.BMI_corrected.mean())/t.BMI_corrected.std(ddof=0)
    y=(t[outcome]-t[outcome].mean())/t[outcome].std(ddof=0)
    design=pd.DataFrame({'BMI':x})
    if confounder=='protocol':
        design['P2']=(t.protocol=='P2').astype(int)
    elif confounder:
        v=t[confounder]
        design[confounder]=(v-v.mean())/v.std(ddof=0)
    model=sm.OLS(y,sm.add_constant(design)).fit(cov_type='HC3')
    lo,hi=model.conf_int().loc['BMI']
    return float(model.params['BMI']),float(lo),float(hi)


def main():
    OUT.mkdir(exist_ok=True)
    frame=pd.read_csv(BASE/'participant_table.csv',dtype={'subject_id':str})
    frame=frame.loc[frame.age_at_scan.between(28,78)].reset_index(drop=True)
    z=np.load(BASE/'z2_pcan.npy')
    pos=pd.read_csv(ROOT/'code/cortical_trajectory_analysis/analysis_results/figure6_modeling/outputs/task6_r7/z_layer/positions.csv')
    nodes=pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    label=(nodes.hemisphere.astype(str)+'_'+nodes.dk_label_name.astype(str)).to_numpy()
    label[nodes.dk_label_name.astype(str).isin(['unknown','corpuscallosum','nan','']).to_numpy()]=''
    for name,val in make_measures(z,label).items(): frame[name]=val
    flow=pd.read_csv(ROOT/'result/cortical_trajectory_analysis/analysis_results/figure7/inputs/cohort_flow_coverage95_n313.csv',
                     dtype={'subject_id':str,'PTID_clean':str,'VISITNUM':str})
    q=pd.read_csv(ROOT/'data/ADRC_harmonized_metadata_QIAL_imaging_matches.csv',
                  dtype={'PTID_clean':str,'VISITNUM':str},low_memory=False)
    d=frame.merge(flow[['subject_id','PTID_clean','VISITNUM']],on='subject_id',validate='one_to_one')
    d=d.merge(q,on=['PTID_clean','VISITNUM'],validate='one_to_one')
    d=d.loc[d.diagnosis_at_scan.eq('Normal')].copy()
    if len(d)!=156:raise RuntimeError('CN count mismatch')
    d['BMI_corrected']=pd.to_numeric(d.BMI_corrected,errors='coerce').where(lambda x:x.between(10,100))
    vals=[aseg_values(s) for s in d.subject_id]
    d['eTIV']=[v[0] for v in vals];d['CSF_ratio']=[v[1] for v in vals]
    def motion(s):
        p=QUAD/s/'qc/quad/qc.json'
        if not p.exists():return np.nan
        return pd.to_numeric(json.loads(p.read_text()).get('qc_mot_rel'),errors='coerce')
    d['eddy_motion']=d.subject_id.map(motion)
    protocol=pd.read_csv(PROTO,dtype={'subject_id':str})[['subject_id','protocol']]
    d=d.merge(protocol,on='subject_id',how='left',validate='one_to_one')
    rows=[]
    for outcome in ['node_PC1_mean_Z','node_PC3_mean_Z']:
        for conf in ['eddy_motion','eTIV','CSF_ratio','protocol']:
            t=d.dropna(subset=['BMI_corrected',outcome,conf]).copy()
            if conf=='protocol':t=t.loc[t.protocol.isin(['P1','P2'])]
            if len(t)<20 or (conf=='protocol' and t.protocol.nunique()<2):
                rows.append(dict(outcome=outcome,confounder=conf,n=len(t),status='descriptive_only_insufficient_data'))
                print('BMI',outcome,conf,len(t),'insufficient',flush=True);continue
            before=fit(t,outcome);after=fit(t,outcome,conf)
            rows.append(dict(outcome=outcome,confounder=conf,n=len(t),status='exploratory',
                             baseline_beta=before[0],baseline_ci_low=before[1],baseline_ci_high=before[2],
                             adjusted_beta=after[0],adjusted_ci_low=after[1],adjusted_ci_high=after[2],
                             beta_change=after[0]-before[0]))
            print('BMI',outcome,conf,len(t),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'bmi_confounder_checks.csv',index=False)
    biomarkers=[]
    for label,col in [('Aβ42/40','ratio'),('p-tau181','PTAU181')]:
        v=(pd.to_numeric(d.AB42,errors='coerce')/pd.to_numeric(d.AB40,errors='coerce')) if col=='ratio' else pd.to_numeric(d[col],errors='coerce')
        v=v.where(np.isfinite(v)&(v>0))
        subset=d.loc[v.notna()].copy();subset['marker']=v[v.notna()]
        n=len(subset)
        for outcome in [c for c in frame.columns if c.startswith(('node_','DK_'))]:
            row=dict(indicator=label,group='CN',measure=outcome,n=n,status='exploratory' if n>=20 else 'descriptive_only_n_below_20')
            if n>=20:
                x=(subset.marker-subset.marker.mean())/subset.marker.std(ddof=0)
                y=subset[outcome]
                if y.std(ddof=0)>0:
                    yy=(y-y.mean())/y.std(ddof=0)
                    model=sm.OLS(yy,sm.add_constant(x)).fit(cov_type='HC3')
                    lo,hi=model.conf_int().iloc[1]
                    cooks=model.get_influence().cooks_distance[0]
                    top=np.argsort(cooks)[-5:]
                    keep=np.ones(n,bool);keep[top]=False
                    row.update(effect=float(model.params.iloc[1]),ci_low=float(lo),ci_high=float(hi),
                               spearman_rho=float(spearmanr(x,y).statistic),
                               beta_without_top5_cooks=float(sm.OLS(yy.to_numpy()[keep],sm.add_constant(x.to_numpy()[keep])).fit(cov_type='HC3').params[1]))
                else:row['status']='descriptive_only_no_outcome_variation'
            biomarkers.append(row)
        print('biomarker',label,n,flush=True)
    pd.DataFrame(biomarkers).to_csv(OUT/'cn_biomarker_associations.csv',index=False)
    (OUT/'metadata.json').write_text(json.dumps({'scope':'requested limited follow-up only','CN_n':len(d),
       'CSF_ratio':'FreeSurfer aseg CSF/ventricle labels 4,5,14,15,24,43,44,72 summed and divided by eTIV',
       'eddy_motion':'eddy QUAD qc_mot_rel','BMI_model':'standardized outcome on standardized BMI; one confounder added separately; HC3 CI; baseline refit on same complete cases',
       'biomarker_model':'CN only; standardized beta; HC3 CI; Spearman rho; top-five Cook sensitivity','figures':'none'},indent=2))
    print('DONE',flush=True)

if __name__=='__main__': main()
