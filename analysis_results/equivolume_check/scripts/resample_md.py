"""Replay the existing sampler for equal-depth verification, then EV depths."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
from analysis_results.figure6_new import run_young_reference as base
sys.path.insert(0,str(REPO/'04_profile_sampling'))
from sample_template_columns import sample_columns,load_metric
from transform_t1_columns_to_dwi import load_transform_matrix,load_dwi_geometry

OUT=REPO/'analysis_results/equivolume_check'


def sample_one(row,nodes,alpha=None):
    metric=load_metric(row.md_image,row.md_image)
    transform=load_transform_matrix(row.transform_path)
    _,mov=load_dwi_geometry(row.md_image)
    result=np.full((4687,21),np.nan)
    for hemi in ['lh','rh']:
        sel=nodes.hemisphere.eq(hemi).to_numpy();v=nodes.loc[sel,'fsaverage_vertex_id'].to_numpy(int)
        with np.load(row['column_'+hemi]) as z:
            if alpha is None:
                points=z['column_points'][v]
            else:
                a=alpha[sel]
                points=(z['pial_endpoint'][v,None,:]*(1-a[:,:,None])+
                        z['white_endpoint'][v,None,:]*a[:,:,None])
            valid=z['mapping_valid'][v]
        profiles,*_=sample_columns(points,valid,metric,transform,mov)
        with np.load(row['clean_profile_'+hemi]) as z:
            profiles[~z['column_valid'][v].astype(bool)]=np.nan
        result[sel]=profiles
    return result


def main():
    c=pd.read_csv(REPO/'analysis_results/validation_pre_nm/task3/representations/log/all_representations/repeat_00/cohort.csv')
    manifest=pd.read_csv(REPO/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')
    nodes=pd.read_csv(base.FIGURE6_ROOT/'ico4_node_metadata.csv').sort_values('node_index')
    assert len(c)==193 and len(nodes)==4687 and np.array_equal(nodes.node_index,np.arange(4687))
    ref=np.load(REPO/'analysis_results/spatial_scale_unified/outputs/inputs/ico4_raw.npy',mmap_mode='r')
    maximum=0.;mask_mismatch=0
    for i,row in enumerate(c.itertuples()):
        sid=row.subject_id;m=manifest.loc[sid]
        old=np.asarray(ref[row.source_row_index]).reshape(4687,21)
        new=sample_one(m,nodes)
        mismatch=int(np.count_nonzero(np.isfinite(old)!=np.isfinite(new)))
        mask_mismatch+=mismatch
        if mismatch:raise AssertionError(f'{sid}: finite-mask mismatch {mismatch}')
        valid=np.isfinite(old)
        diff=float(np.max(abs(old[valid]-new[valid])))
        maximum=max(maximum,diff)
        if diff>=1e-8:raise AssertionError(f'{sid}: equal-depth maximum difference {diff}')
        if i%10==0:print(f'equal depth verified {i+1}/193',flush=True)
    check=dict(n_subjects=193,max_absolute_difference=maximum,n_finite_mask_mismatch=mask_mismatch,passed=True)
    (OUT/'resampling_reproduction.json').write_text(json.dumps(check,indent=2)+'\n')
    print('equal-depth reproduction passed',check,flush=True)
    path=OUT/'equivolume_md.building.npy'
    arr=np.lib.format.open_memmap(path,mode='w+',dtype='float64',shape=(193,4687,21))
    for i,row in enumerate(c.itertuples()):
        sid=row.subject_id;m=manifest.loc[sid]
        with np.load(OUT/'alpha_ev'/f'{sid}.npz') as z:alpha=z['alpha_ev']
        arr[i]=sample_one(m,nodes,alpha)
        if i%10==0:print(f'equivolume sampled {i+1}/193',flush=True)
    arr.flush();del arr
    path.rename(OUT/'equivolume_md.npy')
    (OUT/'resampling_metadata.json').write_text(json.dumps(dict(n_subjects=193,n_nodes=4687,n_depths=21,
        interpolation_order=1,reference='ico4_raw.npy',status='complete'),indent=2)+'\n')

if __name__=='__main__':main()
