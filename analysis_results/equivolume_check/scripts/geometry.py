"""Step 3 geometry: subject-native areas on unchanged subject columns."""
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
from analysis_results.figure6_new import run_young_reference as base
from equivolume import beta_equal_area_safe
OUT=REPO/'analysis_results/equivolume_check'


def main():
    roster=pd.read_csv(REPO/'analysis_results/validation_pre_nm/task3/representations/log/all_representations/repeat_00/cohort.csv')
    manifest=pd.read_csv(REPO/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')
    assert len(roster)==193 and set(roster.subject_id).issubset(manifest.index)
    nodes=pd.read_csv(base.FIGURE6_ROOT/'ico4_node_metadata.csv').sort_values('node_index')
    assert len(nodes)==4687 and np.array_equal(nodes.node_index,np.arange(4687))
    template='/home/apps/freesurfer/subjects/fsaverage/surf/'
    curvature=np.empty(4687);sulc=np.empty(4687)
    for hemi in ['lh','rh']:
        sel=nodes.hemisphere.eq(hemi).to_numpy()
        vertex=nodes.loc[sel,'fsaverage_vertex_id'].to_numpy(int)
        curvature[sel]=fs.read_morph_data(template+hemi+'.curv')[vertex]
        sulc[sel]=fs.read_morph_data(template+hemi+'.sulc')[vertex]
    depth=np.linspace(0,1,21)
    disp=np.full((193,4687,21),np.nan,np.float32)
    correlations=[];voxel=[];missing=[]
    adir=OUT/'alpha_ev';adir.mkdir(exist_ok=True)
    for i,sid in enumerate(roster.subject_id):
        m=manifest.loc[sid];alpha=np.full((4687,21),np.nan,np.float32)
        thick=np.full(4687,np.nan);length=np.full(4687,np.nan)
        for hemi in ['lh','rh']:
            sel=nodes.hemisphere.eq(hemi).to_numpy();v=nodes.loc[sel,'fsaverage_vertex_id'].to_numpy(int)
            with np.load(m['column_'+hemi]) as z:
                assert np.array_equal(z['fsaverage_vertex_id'],np.arange(163842))
                ids=z['source_vertex_ids'][v];w=z['barycentric_weights'][v]
                valid=z['column_valid'][v].astype(bool)
                thick[sel]=z['cortical_thickness'][v]
                length[sel]=z['column_length'][v]
            surf=str(m.freesurfer_subject_dir)+'/surf/'+hemi
            aw_native=fs.read_morph_data(surf+'.area')
            ap_native=fs.read_morph_data(surf+'.area.pial')
            ix=np.where(sel)[0];ix=ix[valid]
            aw=(aw_native[ids[valid]]*w[valid]).sum(1)
            ap=(ap_native[ids[valid]]*w[valid]).sum(1)
            if not (np.isfinite(aw).all() and np.isfinite(ap).all() and (aw>0).all() and (ap>0).all()):
                raise AssertionError(f'{sid} {hemi}: invalid mapped surface area')
            values=np.stack([beta_equal_area_safe(t,aw,ap) for t in depth],axis=1)
            if not (np.isfinite(values).all() and np.all(np.diff(values,axis=1)>=-1e-10)
                    and np.all(values[:,0]==0) and np.all(values[:,-1]==1)):
                raise AssertionError(f'{sid} {hemi}: invalid equivolume depth')
            alpha[ix]=values
        np.savez_compressed(adir/f'{sid}.npz',alpha_ev=alpha,subject_id=sid,node_index=np.arange(4687))
        disp[i]=abs(alpha-depth)*length[:,None]
        missing.append(dict(subject_id=sid,n_missing_alpha=int(np.count_nonzero(~np.isfinite(alpha).all(1)))))
        node_disp=np.nanmean(disp[i],axis=1)
        for variable,x in [('template_curvature',curvature),('template_sulc',sulc),('local_thickness',thick)]:
            keep=np.isfinite(node_disp)&np.isfinite(x)
            correlations.append(dict(subject_id=sid,variable=variable,n_nodes=int(keep.sum()),rho=float(spearmanr(node_disp[keep],x[keep]).statistic)))
        vox=nib.load(m.md_image).header.get_zooms()[:3]
        voxel.append((sid,*map(float,vox)))
        if i%10==0:print(f'geometry {i+1}/193',flush=True)
    vox=pd.DataFrame(voxel,columns=['subject_id','voxel_x_mm','voxel_y_mm','voxel_z_mm'])
    assert np.isfinite(vox.iloc[:,1:].to_numpy()).all()
    summary=[]
    for k in range(21):
        a=disp[:,:,k];a=a[np.isfinite(a)]
        summary.append(dict(depth_index=k,depth_fraction=depth[k],n_samples=len(a),median_mm=float(np.median(a)),
                            p95_mm=float(np.quantile(a,.95)),max_mm=float(np.max(a)),
                            p95_over_fwhm=float(np.quantile(a,.95)/2.12),
                            p95_over_fwhm_half=float(np.quantile(a,.95)/1.06),
                            p95_over_min_voxel=float(np.quantile(a,.95)/vox.iloc[:,1:].to_numpy().min())))
    pd.DataFrame(summary).to_csv(OUT/'geometry_displacement_summary.csv',index=False)
    pd.DataFrame(correlations).to_csv(OUT/'geometry_correlations_by_subject.csv',index=False)
    pd.DataFrame(missing).to_csv(OUT/'geometry_missing_by_subject.csv',index=False)
    vox.to_csv(OUT/'dwi_voxel_sizes.csv',index=False)
    # Compact wide CSV: one subject-node row, 21 depth-specific displacement columns.
    with open(OUT/'geometry_displacement.csv','w') as f:
        f.write('subject_id,node_index,'+','.join(f'disp_mm_depth_{k:02d}' for k in range(21))+'\n')
        for i,sid in enumerate(roster.subject_id):
            pd.DataFrame(disp[i],columns=[f'disp_mm_depth_{k:02d}' for k in range(21)]).assign(
                subject_id=sid,node_index=np.arange(4687)).to_csv(f,index=False,header=False,
                    columns=['subject_id','node_index']+[f'disp_mm_depth_{k:02d}' for k in range(21)],float_format='%.9g')
    corr=pd.DataFrame(correlations);rng=np.random.default_rng(20261206)
    rows=[]
    for name,g in corr.groupby('variable'):
        x=g.rho.to_numpy();idx=rng.integers(0,len(x),size=(10000,len(x)))
        boots=np.median(x[idx],axis=1)
        rows.append(dict(variable=name,median_rho=float(np.median(x)),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975))))
    pd.DataFrame(rows).to_csv(OUT/'geometry_correlations_summary.csv',index=False)
    (OUT/'geometry_metadata.json').write_text(json.dumps(dict(n_subjects=193,n_nodes=4687,
        n_missing_alpha=int(sum(x['n_missing_alpha'] for x in missing)),voxel_unique=vox.iloc[:,1:].drop_duplicates().values.tolist()),indent=2)+'\n')

if __name__=='__main__':main()
