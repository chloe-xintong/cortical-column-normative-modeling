"""Refit R9 whole-cortex A/B with and without source-image exclusions (HC3)."""
import json,warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pre_common import *


def main():
    out=ROOT/'r9_addback';out.mkdir(parents=True,exist_ok=True)
    oldroot=REPO/'analysis_results/figure6_modeling/outputs/depth_contrast_r9'
    nodes=pd.read_csv(oldroot/'node_mask.csv');nodes=nodes[nodes.in_mask].copy();assert len(nodes)==4517
    cached=pd.read_csv(oldroot/'participant_values.csv').set_index('subject_id')
    allpeople=cohort('addback');values=[]
    sources=[oldroot/'participant_values.csv',oldroot/'node_mask.csv']
    for person in allpeople.itertuples():
        sid=person.subject_id
        if sid in cached.index:
            old=cached.loc[sid]
            assert np.isclose(old.age,person.age_at_scan)
            assert int(old.sex)==int(person.sex_code)
            row=dict(subject_id=sid,outer=float(old.outer_original),inner=float(old.inner_original),ribbon=float(old.ribbon_original),
                local_mean_thickness=float(old.thickness),n_valid_nodes=int(old.n_valid_nodes),source='frozen R9 subject-level independent summaries, no fitted estimates reused')
        else:
            pp=[];tt=[]
            for hemi in ['lh','rh']:
                ids=nodes[nodes.hemisphere.eq(hemi)].fsaverage_vertex_id.to_numpy(int)
                path=Path('/mnt/newStor/paros/paros_WORK/xintong/results/fsaverage_result/columns')/sid/'profiles'/f'{sid}_{hemi}_md_profiles.npz';sources.append(path)
                with np.load(path) as z:
                    p=z['profiles'][ids].astype(float);valid=(z['column_valid'][ids]&z['in_analysis_mask'][ids]).astype(bool)
                    p[~valid]=np.nan;pp.append(p);tt.append(z['cortical_thickness'][ids].astype(float))
            p=np.concatenate(pp);th=np.concatenate(tt);valid=(np.isfinite(p)&(p>0)).all(-1);p[~valid]=np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                row=dict(subject_id=sid,outer=float(np.nanmean(p[:,4:8].mean(-1))),inner=float(np.nanmean(p[:,13:17].mean(-1))),
                    ribbon=float(np.nanmean(p.mean(-1))),local_mean_thickness=float(np.nanmean(np.where(np.isfinite(th),th,np.nan))),n_valid_nodes=int(valid.sum()),source='recomputed original raw profiles on same fixed 4517-node mask')
        values.append(row)
    values=pd.DataFrame(values);rows=[];frames=[]
    for mode in ['main','addback']:
        c=cohort(mode).merge(values,on='subject_id',validate='one_to_one');assert len(c)==len(cohort(mode))
        c['C_raw']=c.outer-c.inner;c['age_decade']=c.age_at_scan/10
        for model in ['A','B']:
            x=pd.DataFrame(dict(intercept=np.ones(len(c)),age_decade=c.age_decade-c.age_decade.mean(),sex=c.sex_binary,
                thickness=c.local_mean_thickness-c.local_mean_thickness.mean()))
            if model=='B':x['full_depth_mean_MD']=c.ribbon-c.ribbon.mean()
            fit=sm.OLS(c.C_raw,x,missing='raise').fit(cov_type='HC3');lo,hi=fit.conf_int().loc['age_decade']
            rows.append(dict(cohort=mode,model=model,n_subjects=int(fit.nobs),n_fixed_mask_nodes=4517,
                beta_age_per_decade_raw_MD=float(fit.params.age_decade),ci95_low_raw_MD=float(lo),ci95_high_raw_MD=float(hi),
                beta_age_in_1e3_MD=float(fit.params.age_decade*1000),ci95_low_in_1e3_MD=float(lo*1000),ci95_high_in_1e3_MD=float(hi*1000),p_HC3=float(fit.pvalues.age_decade)))
        frames.append(c.assign(cohort=mode))
    result=pd.DataFrame(rows);result.to_csv(out/'R9_AB_HC3_main_and_addback.csv',index=False)
    pd.concat(frames).to_csv(out/'participant_values.csv',index=False)
    changes=[]
    for model in ['A','B']:
        d=result[result.model.eq(model)].set_index('cohort');a=d.loc['main','beta_age_per_decade_raw_MD'];b=d.loc['addback','beta_age_per_decade_raw_MD']
        changes.append(dict(model=model,change_addback_minus_main=b-a,percent_change=100*(b-a)/a))
    pd.DataFrame(changes).to_csv(out/'age_slope_changes.csv',index=False)
    (out/'run_metadata.json').write_text(json.dumps(metadata(len(cohort()),n_addback=len(allpeople),
        input_sha256={str(p):digest(p) for p in sources},source_sha256=digest(__file__),
        scope='user-authorized source-image addback sensitivity only; no task4-9 computations',
        thickness_covariate='same R9 whole-cortex mean local thickness over fixed4517 nodes, not the full-fsaverage global thickness'),indent=2)+'\n')
    print(result.to_string(index=False))


if __name__=='__main__':main()
