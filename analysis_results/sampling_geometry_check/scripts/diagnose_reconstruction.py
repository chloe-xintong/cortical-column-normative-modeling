"""Diagnose the failed native-normal coordinate check on its two subjects."""
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, map_coordinates

REPO=Path(__file__).resolve().parents[3]
OUT=REPO/'analysis_results/sampling_geometry_check'
sys.path.insert(0,str(OUT/'scripts'))
from validate_native_coordinates import vertex_normals
sys.path.insert(0,str(REPO/'04_profile_sampling'))
from transform_t1_columns_to_dwi import load_transform_matrix,load_dwi_geometry,transform_points_to_dwi


def bins_for(curv,valid):
    out=np.full(len(curv),'outside_cortex',dtype=object)
    for sign,label in [(curv>=0,'convex'),(curv<0,'concave')]:
        subset=valid&sign
        q=np.quantile(abs(curv[subset]),[.2,.4,.6,.8,.9,.99])
        intervals=['0-20','20-40','40-60','60-80','80-90','90-99','99-100']
        idx=np.searchsorted(q,abs(curv[subset]),side='right')
        out[subset]=[f'{label}_{intervals[i]}' for i in idx]
    return out


def main():
    manifest=pd.read_csv(REPO/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')
    failures_rows=[]; counts={}; n_points=0; n_fail=0; edge_all=edge_fail=wall_all=wall_fail=0
    for sid in ['D0184','D0086']:
        m=manifest.loc[sid]
        image=nib.load(m.md_image);volume=image.get_fdata(dtype=np.float64)
        mask=nib.load(m.dwi_brain_mask).get_fdata()>0
        assert mask.shape==volume.shape
        edge_distance=distance_transform_edt(mask,sampling=image.header.get_zooms()[:3])
        grad=np.gradient(volume)
        physical=np.linalg.inv(image.affine[:3,:3]).T
        reg=load_transform_matrix(m.transform_path);_,mov=load_dwi_geometry(m.md_image)
        for hemi in ['lh','rh']:
            surface=str(m.freesurfer_subject_dir)+'/surf/'+hemi
            vertices,faces=fs.read_geometry(surface+'.white')
            thickness=fs.read_morph_data(surface+'.thickness')
            normal=vertex_normals(vertices,faces)
            curvature=fs.read_morph_data(surface+'.curv')
            cortex=np.zeros(len(vertices),bool)
            cortex[fs.read_label(str(m.freesurfer_subject_dir)+'/label/'+hemi+'.cortex.label').astype(int)]=True
            bins=bins_for(curvature,cortex)
            folder=OUT/'native_validation'/sid/hemi
            for depth in range(21):
                frac=1-depth/20
                points=vertices+frac*thickness[:,None]*normal
                coords=transform_points_to_dwi(points,reg,mov)-1
                inside=((coords>=0)&(coords<=np.array(volume.shape)-1)).all(1)
                actual=np.asarray(nib.load(folder/f'depth_{depth:02d}.mgh').dataobj).reshape(-1)
                valid=inside&np.isfinite(actual)&(abs(actual)>1e-12)
                ids=np.where(valid)[0];c=coords[ids]
                predicted=map_coordinates(volume,c.T,order=1,mode='nearest')
                rel=abs(predicted-actual[ids])/abs(actual[ids])
                voxel_grad=np.column_stack([map_coordinates(g,c.T,order=1,mode='nearest') for g in grad])
                grad_mm=np.linalg.norm(voxel_grad@physical.T,axis=1)
                offset=np.divide(abs(predicted-actual[ids]),grad_mm,out=np.full(len(ids),np.nan),where=grad_mm>1e-12)
                mask_value=map_coordinates(mask.astype(float),c.T,order=0,mode='nearest')>0
                dist=map_coordinates(edge_distance,c.T,order=1,mode='nearest')
                edge=mask_value&(dist<=1.0)
                selected=rel>1e-4
                n_points+=len(ids);n_fail+=int(selected.sum())
                edge_all+=int(edge.sum());edge_fail+=int(edge[selected].sum())
                wall_all+=int((~cortex[ids]).sum());wall_fail+=int((~cortex[ids[selected]]).sum())
                for label in np.unique(bins[ids]):
                    in_bin=bins[ids]==label
                    total,bad=counts.get(label,(0,0))
                    counts[label]=(total+int(in_bin.sum()),bad+int((in_bin&selected).sum()))
                fail_ids=ids[selected]
                failures_rows.append(pd.DataFrame(dict(subject_id=sid,hemisphere=hemi,depth_index=depth,
                    native_vertex_id=fail_ids,relative_error=rel[selected],absolute_md_error=abs(predicted-actual[ids])[selected],
                    gradient_md_per_mm=grad_mm[selected],implied_offset_mm=offset[selected],in_brain_mask=mask_value[selected],
                    within_1mm_brain_mask_edge=edge[selected],medial_wall=~cortex[fail_ids],curvature_bin=bins[fail_ids])))
                print(f'{sid} {hemi} {depth}/20: {selected.sum()}/{len(ids)}',flush=True)
    failures=pd.concat(failures_rows,ignore_index=True)
    summary=dict(n_points=n_points,n_above_1e_4=n_fail,
        fraction_above_1e_4=float(n_fail/n_points),
        all_at_mask_edge_fraction=float(edge_all/n_points),failed_at_mask_edge_fraction=float(edge_fail/n_fail),
        all_medial_wall_fraction=float(wall_all/n_points),failed_medial_wall_fraction=float(wall_fail/n_fail),
        implied_offset_median_mm=float(failures.implied_offset_mm.median()),
        implied_offset_p95_mm=float(failures.implied_offset_mm.quantile(.95)),
        implied_offset_max_mm=float(failures.implied_offset_mm.max()))
    (OUT/'reconstruction_diagnostic.json').write_text(json.dumps(summary,indent=2)+'\n')
    failures.to_csv(OUT/'reconstruction_outliers.csv',index=False)
    table=pd.DataFrame([dict(curvature_bin=k,n_points=v[0],n_above_1e_4=v[1],fraction_above_1e_4=v[1]/v[0]) for k,v in counts.items()])
    table.to_csv(OUT/'reconstruction_curvature_bins.csv',index=False)
    print(summary)

if __name__=='__main__':main()
