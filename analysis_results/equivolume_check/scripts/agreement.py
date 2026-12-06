"""Step 5 agreement, matching Figure 2 profile metrics on common valid nodes."""
import json
import sys
from pathlib import Path

import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
from analysis_results.figure6_new import run_young_reference as base
from analysis_results.figure2.figure2_method_comparison import profile_correlation
OUT=REPO/'analysis_results/equivolume_check'


def main():
    assert json.loads((OUT/'resampling_reproduction.json').read_text())['passed']
    roster=pd.read_csv(REPO/'analysis_results/validation_pre_nm/task3/representations/log/all_representations/repeat_00/cohort.csv')
    nodes=pd.read_csv(base.FIGURE6_ROOT/'ico4_node_metadata.csv').sort_values('node_index')
    curv=np.empty(4687)
    for hemi in ['lh','rh']:
        sel=nodes.hemisphere.eq(hemi).to_numpy();v=nodes.loc[sel,'fsaverage_vertex_id'].to_numpy(int)
        curv[sel]=fs.read_morph_data('/home/apps/freesurfer/subjects/fsaverage/surf/'+hemi+'.curv')[v]
    old=np.load(REPO/'analysis_results/spatial_scale_unified/outputs/inputs/ico4_raw.npy',mmap_mode='r')
    new=np.load(OUT/'equivolume_md.npy',mmap_mode='r')
    assert new.shape==(193,4687,21)
    rows=[];depth_rows=[]
    for i,r in enumerate(roster.itertuples()):
        a=np.asarray(old[r.source_row_index]).reshape(4687,21)
        b=np.asarray(new[i]);valid=np.isfinite(a).all(1)&np.isfinite(b).all(1)
        assert valid.sum()>4000
        x=a[valid];y=b[valid]
        rho=profile_correlation(x,y)
        mae=np.mean(abs(y-x),axis=1)
        denom=np.median(abs(x),axis=1)+np.median(abs(y),axis=1)
        snmae=200*mae/denom
        curvature_rho=spearmanr(abs(curv[valid]),mae).statistic
        rows.append(dict(subject_id=r.subject_id,n_valid_nodes=int(valid.sum()),median_profile_r=float(np.nanmedian(rho)),
                         median_snmae_pct=float(np.nanmedian(snmae)),curvature_mae_spearman=float(curvature_rho)))
        for depth in range(21):
            xx=x[:,depth];yy=y[:,depth]
            depth_rows.append(dict(subject_id=r.subject_id,depth_index=depth,
                                   across_node_r=float(np.corrcoef(xx,yy)[0,1])))
    subject=pd.DataFrame(rows);subject.to_csv(OUT/'agreement_by_subject.csv',index=False)
    pd.DataFrame(depth_rows).to_csv(OUT/'agreement_by_depth_subject.csv',index=False)
    rng=np.random.default_rng(20261206);idx=rng.integers(0,193,size=(10000,193))
    summary=[]
    for metric in ['median_profile_r','median_snmae_pct','curvature_mae_spearman']:
        a=subject[metric].to_numpy();boot=np.median(a[idx],axis=1)
        summary.append(dict(comparison='equivolume_vs_equidistant',metric=metric,estimate=float(np.median(a)),
                            ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    for metric,estimate in [('median_profile_r',.997),('median_snmae_pct',1.7),('curvature_mae_spearman',.004)]:
        summary.append(dict(comparison='O3_vs_O2_Column_reference',metric=metric,estimate=estimate,ci_low=np.nan,ci_high=np.nan))
    pd.DataFrame(summary).to_csv(OUT/'agreement_metrics.csv',index=False)
    d=pd.DataFrame(depth_rows).groupby('depth_index').across_node_r.agg(['median',lambda x:np.quantile(x,.025),lambda x:np.quantile(x,.975)]).reset_index()
    d.columns=['depth_index','median_r','p025_r','p975_r'];d.to_csv(OUT/'agreement_depth_summary.csv',index=False)

if __name__=='__main__':main()
