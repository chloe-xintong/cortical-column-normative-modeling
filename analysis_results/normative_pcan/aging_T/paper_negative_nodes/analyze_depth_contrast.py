"""R9 Model A depth contrast in A8 PC2 negative-CI node clusters."""
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_results.figure6_modeling import v4z,depth_contrast_r9 as r9

OUT=Path(__file__).resolve().parent
flags=pd.read_csv(OUT/'node_flags.csv')
cluster=pd.read_csv(OUT/'clusters.csv')
c=v4z.cohort(False)
assert c['y'].shape==(193,4687,21)
groups=[('all_27_PC2_negative_CI',np.flatnonzero(flags.PC2_negative_ci.to_numpy()))]
for row in cluster.itertuples(index=False):
    if row.pc=='PC2':
        groups.append((f'PC2_cluster_{row.cluster_id}_{row.hemisphere}_{row.dominant_region}',
                       np.fromstring(str(row.node_positions),sep=',',dtype=int)))
rows=[]
for name,idx in groups:
    profile=c['y'][:,idx]
    outer,inner,_=r9.contrast(profile)
    with np.errstate(invalid='ignore'):
        contrast=np.nanmean((outer-inner)*1e3,axis=1)
        thickness=np.nanmean(c['thick'][:,idx],axis=1)
    valid=np.isfinite(contrast)&np.isfinite(thickness)&np.isfinite(c['age'])&np.isin(c['sex'],[1,2])
    frame=pd.DataFrame(dict(age_decade=c['age'][valid]/10,sex=c['sex'][valid],thickness=thickness[valid]))
    fit,estimate,_=r9.ols_hc3(contrast[valid],r9.design(frame,'A'))
    rows.append(dict(group=name,n_nodes=len(idx),n_subjects=valid.sum(),
                     beta_per_decade=estimate['beta'],ci_low=estimate['ci_low'],ci_high=estimate['ci_high'],
                     units='1e-3 mm2/s per decade'))
pd.DataFrame(rows).to_csv(OUT/'depth_contrast_model_A.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
