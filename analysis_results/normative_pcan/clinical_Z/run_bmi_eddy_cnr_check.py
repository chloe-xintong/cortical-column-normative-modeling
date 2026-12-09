"""BMI sensitivity to eddy QUAD b=800 shell CNR; point estimates only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from analysis_results.normative_pcan.clinical_Z.run_limited_followup import BASE, ROOT, QUAD

OUT=BASE/'md_thickness_compare'

def main():
    f=pd.read_csv(BASE/'participant_table.csv',dtype={'subject_id':str})
    f=f.loc[f.age_at_scan.between(28,78)].reset_index(drop=True)
    z=np.load(BASE/'z2_pcan.npy')
    th=np.load(OUT/'thickness_z2.npy')
    if len(f)!=len(z) or th.shape!=(len(f),z.shape[1]):raise RuntimeError('Score alignment mismatch')
    for k in [0,2]:f[f'MD_PC{k+1}_mean_Z']=np.nanmean(z[:,:,k],axis=1)
    f['thickness_mean_Z_thinning']=-np.nanmean(th,axis=1)
    f['thickness_Z_lt_minus2']=(np.isfinite(th)&(th< -2)).sum(1)/np.isfinite(th).sum(1)
    f=f.loc[f.diagnosis_at_scan.eq('Normal')].copy()
    f['BMI']=pd.to_numeric(f.BMI_corrected,errors='coerce') if 'BMI_corrected' in f else np.nan
    flow=pd.read_csv(ROOT/'result/cortical_trajectory_analysis/analysis_results/figure7/inputs/cohort_flow_coverage95_n313.csv',
                     dtype={'subject_id':str,'PTID_clean':str,'VISITNUM':str})
    q=pd.read_csv(ROOT/'data/ADRC_harmonized_metadata_QIAL_imaging_matches.csv',
                  dtype={'PTID_clean':str,'VISITNUM':str},low_memory=False)
    f=f.merge(flow[['subject_id','PTID_clean','VISITNUM']],on='subject_id',validate='one_to_one')
    f=f.merge(q[['PTID_clean','VISITNUM','BMI_corrected']],on=['PTID_clean','VISITNUM'],validate='one_to_one')
    f['BMI']=pd.to_numeric(f.BMI_corrected,errors='coerce').where(lambda x:x.between(10,100))
    def cnr(s):
        p=QUAD/s/'qc/quad/qc.json'
        if not p.exists():return np.nan
        d=json.loads(p.read_text())
        a=d.get('qc_cnr_avg')
        if d.get('data_unique_bvals')==[800] and isinstance(a,list) and len(a)>1:
            return float(a[1])
        return np.nan
    f['b800_CNR']=f.subject_id.map(cnr)
    rows=[]
    for outcome in ['MD_PC1_mean_Z','MD_PC3_mean_Z','thickness_mean_Z_thinning','thickness_Z_lt_minus2']:
        t=f.dropna(subset=['BMI','b800_CNR',outcome]).copy()
        x=(t.BMI-t.BMI.mean())/t.BMI.std(ddof=0)
        y=(t[outcome]-t[outcome].mean())/t[outcome].std(ddof=0)
        c=(t.b800_CNR-t.b800_CNR.mean())/t.b800_CNR.std(ddof=0)
        b0=sm.OLS(y,sm.add_constant(x)).fit(cov_type='HC3').params.iloc[1]
        b1=sm.OLS(y,sm.add_constant(pd.DataFrame({'BMI':x,'b800_CNR':c}))).fit(cov_type='HC3').params['BMI']
        rows.append(dict(indicator='BMI (CN)',measure=outcome,confounder='eddy QUAD b800 CNR',n=len(t),
                         baseline_beta=b0,adjusted_beta=b1))
    pd.DataFrame(rows).to_csv(OUT/'bmi_eddy_cnr_points.csv',index=False)
    combined=OUT/'bmi_confounder_points.csv'
    prior=pd.read_csv(combined)
    prior=prior.loc[prior.confounder.ne('eddy QUAD b800 CNR')]
    pd.concat([prior,pd.DataFrame(rows)],ignore_index=True).to_csv(combined,index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
