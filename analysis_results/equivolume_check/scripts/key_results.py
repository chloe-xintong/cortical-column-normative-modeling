"""Recompute R9 contrasts and Figure 3 kernels on paired CN193 ico4 profiles."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
from analysis_results.figure6_new import run_young_reference as base
from analysis_results.figure6_modeling import depth_contrast_r9 as r9
sys.path.insert(0,str(REPO/'analysis_results/figure3/computation'))
from figure3_statistics import center_profiles,weighted_pca,thickness_effect
OUT=REPO/'analysis_results/equivolume_check'


def main():
    assert json.loads((OUT/'resampling_reproduction.json').read_text())['passed']
    roster=pd.read_csv(REPO/'analysis_results/validation_pre_nm/task3/representations/log/all_representations/repeat_00/cohort.csv')
    pve=np.load(OUT/'equivolume_md.npy',mmap_mode='r')
    ed=np.load(REPO/'analysis_results/spatial_scale_unified/outputs/inputs/ico4_raw.npy',mmap_mode='r')
    thickness=np.load(base.FIGURE6_ROOT/'inputs/X_ico4_local_freesurfer_thickness.npy',mmap_mode='r')
    mask=pd.read_csv(r9.ROOT/'depth_contrast_r9/node_mask.csv').in_mask.to_numpy(bool)
    assert mask.sum()==4517
    people=pd.read_csv(r9.ROOT/'depth_contrast_r9/participants.csv').set_index('subject_id').loc[roster.subject_id].reset_index()
    x=np.asarray(ed[roster.source_row_index.to_numpy(int)]).reshape(193,4687,21)
    y=np.asarray(pve)
    t=np.asarray(thickness[roster.source_row_index.to_numpy(int)])
    common=np.isfinite(x).all(-1)&np.isfinite(y).all(-1)&np.isfinite(t)&(t>0)
    assert np.all(common.sum(1)>4000)
    # Paired support for both sampling schemes in each subject.
    x=np.where(common[:,:,None],x,np.nan);y=np.where(common[:,:,None],y,np.nan)
    age_rows=[];pca_rows=[];pca_vectors={};curve_rows=[];pca_stats={}
    rng=np.random.default_rng(20261206)
    boot_idx=rng.integers(0,193,size=(10000,193))
    weights=np.zeros((10000,193),int)
    for i,indices in enumerate(boot_idx):weights[i]=np.bincount(indices,minlength=193)
    for label,a in [('equidistant',x),('equivolume',y)]:
        vals,th,_=r9.whole_cortex(a[:,mask],np.full((193,mask.sum()),np.nan),t[:,mask])
        frame=people.assign(age_decade=people.age/10,sex=people.SUBJECT_SEX,thickness=th)
        fr=r9.frames(frame,vals)
        point,_=r9.fit_all(fr)
        boot=r9.bootstrap(fr,10000,20261206)
        for row in point.itertuples():
            z=boot[f'{row.model}_{row.boundary}'].to_numpy()
            age_rows.append(dict(analysis='depth_contrast',scheme=label,model=row.model,boundary=row.boundary,
                estimate=float(row.beta),ci_low=float(np.quantile(z,.025)),ci_high=float(np.quantile(z,.975)),unit='1e-3 mm2/s per decade'))
        means=np.empty((193,21));moments=np.empty((193,21,21))
        tt=np.empty(193);ty=np.empty((193,21));yy=np.empty((193,21))
        for i in range(193):
            valid=common[i];prof=a[i,valid];tc=t[i,valid]-t[i,valid].mean();xc=prof-prof.mean(axis=0)
            shaped=center_profiles(prof)
            means[i]=shaped.mean(0);moments[i]=shaped.T@shaped/len(shaped)
            tt[i]=tc@tc;ty[i]=tc@xc;yy[i]=(xc*xc).sum(0)
        mean,eig,vec,_,_=weighted_pca(means,moments)
        pca_vectors[label]=vec[:,:3]
        pca_stats[label]=(means,moments)
        ratio=eig/eig.sum()
        for k in range(3):
            vals=[]
            for counts in weights[:2000]:
                _,ev,_,_,_=weighted_pca(means,moments,counts)
                vals.append(ev[k]/ev.sum())
            pca_rows.append(dict(scheme=label,component=k+1,explained_variance_ratio=float(ratio[k]),
                                 ci_low=float(np.quantile(vals,.025)),ci_high=float(np.quantile(vals,.975))))
        _,_,pr=thickness_effect(tt,ty,yy);_,_,br=thickness_effect(tt,ty,yy,weights)
        for depth in range(21):
            curve_rows.append(dict(scheme=label,depth_index=depth,partial_r2=float(pr[0,depth]),
                                   ci_low=float(np.quantile(br[:,depth],.025)),ci_high=float(np.quantile(br[:,depth],.975))))
    for k in range(3):
        corr=float(np.corrcoef(pca_vectors['equidistant'][:,k],pca_vectors['equivolume'][:,k])[0,1])
        boot_corr=[]
        ed_means,ed_moments=pca_stats['equidistant']
        ev_means,ev_moments=pca_stats['equivolume']
        for counts in weights[:2000]:
            _,_,ed_vectors,_,_=weighted_pca(ed_means,ed_moments,counts)
            _,_,ev_vectors,_,_=weighted_pca(ev_means,ev_moments,counts)
            boot_corr.append(abs(np.corrcoef(ed_vectors[:,k],ev_vectors[:,k])[0,1]))
        for row in pca_rows:
            if row['component']==k+1:
                row['loading_correlation_with_equidistant']=1. if row['scheme']=='equidistant' else corr
                row['loading_corr_ci_low']=1. if row['scheme']=='equidistant' else float(np.quantile(boot_corr,.025))
                row['loading_corr_ci_high']=1. if row['scheme']=='equidistant' else float(np.quantile(boot_corr,.975))
    pd.DataFrame(age_rows).to_csv(OUT/'depth_contrast_comparison.csv',index=False)
    pd.DataFrame(pca_rows).to_csv(OUT/'pca_comparison.csv',index=False)
    pd.DataFrame(curve_rows).to_csv(OUT/'thickness_partial_r2_comparison.csv',index=False)
    np.savez(OUT/'pca_loadings.npz',equidistant=pca_vectors['equidistant'],equivolume=pca_vectors['equivolume'])
    pd.DataFrame(curve_rows).sort_values('partial_r2').groupby('scheme').tail(1).to_csv(OUT/'thickness_peak_comparison.csv',index=False)
    summary=[]
    for row in age_rows:summary.append(dict(item=f"depth_{row['model']}_{row['boundary']}",scheme=row['scheme'],estimate=row['estimate'],ci_low=row['ci_low'],ci_high=row['ci_high']))
    for row in pca_rows:summary.append(dict(item=f"PC{row['component']}_variance_ratio",scheme=row['scheme'],estimate=row['explained_variance_ratio'],ci_low=row['ci_low'],ci_high=row['ci_high']))
    for row in pca_rows:
        if row['scheme']=='equivolume':
            summary.append(dict(item=f"PC{row['component']}_loading_correlation",scheme=row['scheme'],
                estimate=row['loading_correlation_with_equidistant'],ci_low=row['loading_corr_ci_low'],ci_high=row['loading_corr_ci_high']))
    for row in pd.DataFrame(curve_rows).sort_values('partial_r2').groupby('scheme').tail(1).to_dict('records'):
        summary.append(dict(item='thickness_partial_r2_peak',scheme=row['scheme'],estimate=row['partial_r2'],
                            ci_low=row['ci_low'],ci_high=row['ci_high'],depth_index=row['depth_index']))
    pd.DataFrame(summary).to_csv(OUT/'key_results_comparison.csv',index=False)

if __name__=='__main__':main()
