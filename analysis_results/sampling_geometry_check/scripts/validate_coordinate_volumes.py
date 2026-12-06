"""Gate empirically sampled O2-FS coordinates against complete-flow MD."""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'analysis_results/sampling_geometry_check'
DATA=OUT/'coordinate_validation'
M=pd.read_csv(ROOT/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')

def main(space):
    sfx='' if space=='fsaverage' else '_native'
    rows=[];badrows=[];total=ok=0;edge_total=edge_bad=0
    for sid in ('D0184','D0086'):
        image=nib.load(M.loc[sid,'md_image']);volume=image.get_fdata(dtype=np.float64)
        grad=np.gradient(volume);physical=np.linalg.inv(image.affine[:3,:3]).T
        inv=np.linalg.inv(image.affine)
        for hemi in ('lh','rh'):
            folder=(DATA/sid/hemi) if space=='fsaverage' else (DATA/'native'/sid/hemi)
            for depth in range(21):
                values={key:np.asarray(nib.load(folder/f'{key}_depth_{depth:02d}.mgh').dataobj).reshape(-1) for key in ('md','x','y','z')}
                n=len(values['md']);assert all(len(v)==n for v in values.values())
                if space=='fsaverage':assert n==163842
                xyz=np.column_stack([values[key] for key in 'xyz'])
                vox=xyz@inv[:3,:3].T+inv[:3,3]
                finite=np.isfinite(vox).all(1)&np.isfinite(values['md'])&(abs(values['md'])>1e-12)
                # Coordinates within one interpolation cell of a volume boundary are reported separately.
                fov_edge=((vox<1)|(vox>np.array(volume.shape)-2)).any(1)
                in_fov=((vox>=0)&(vox<=np.array(volume.shape)-1)).all(1)
                ids=np.where(finite&in_fov)[0];c=vox[ids]
                predicted=map_coordinates(volume,c.T,order=1,mode='nearest')
                actual=values['md'][ids]
                abs_err=abs(predicted-actual);rel=abs_err/abs(actual)
                local_grad=np.column_stack([map_coordinates(g,c.T,order=1,mode='nearest') for g in grad])
                norm=np.linalg.norm(local_grad@physical.T,axis=1)
                offset=np.divide(abs_err,norm,out=np.full(len(ids),np.inf),where=norm>1e-12)
                passes=(rel<1e-4)&(offset<.05)
                edge=fov_edge[ids]
                total+=len(ids);ok+=int(passes.sum())
                edge_total+=int(edge.sum());edge_bad+=int((edge&~passes).sum())
                rows.append(dict(subject_id=sid,hemisphere=hemi,depth_index=depth,n_valid=len(ids),
                                 n_pass=int(passes.sum()),n_rel_fail=int((rel>=1e-4).sum()),
                                 n_offset_fail=int((offset>=.05).sum()),n_fov_edge=int(edge.sum()),
                                 n_outside_fov=int((finite&~in_fov).sum()),max_relative_error=float(rel.max()),
                                 p999_relative_error=float(np.quantile(rel,.999))))
                bad=np.where(~passes|edge)[0]
                badrows.append(pd.DataFrame(dict(subject_id=sid,hemisphere=hemi,depth_index=depth,
                       vertex_id=ids[bad],relative_error=rel[bad],absolute_md_error=abs_err[bad],
                       implied_offset_mm=offset[bad],fov_edge=edge[bad],exceeds_gate=~passes[bad])))
                print(sid,hemi,depth,len(ids),int(passes.sum()),flush=True)
    table=pd.DataFrame(rows);table.to_csv(OUT/f'coordinate_volume_validation{sfx}_by_depth.csv',index=False)
    pd.concat(badrows,ignore_index=True).to_csv(OUT/f'coordinate_volume_flagged_points{sfx}.csv.gz',index=False,compression='gzip')
    result=dict(status='passed' if ok/total>=.999 else 'failed',n_subjects=2,n_points=total,
                n_pass=ok,pass_fraction=ok/total,threshold_fraction=.999,
                relative_error_threshold=1e-4,offset_threshold_mm=.05,
                n_fov_edge=edge_total,n_fov_edge_exceeds_gate=edge_bad,
                n_outside_fov=int(table.n_outside_fov.sum()),
                max_relative_error=float(table.max_relative_error.max()),
                workflow='mri_vol2surf --trgsubject fsaverage' if space=='fsaverage' else 'mri_vol2surf native surface (no --trgsubject)')
    (OUT/f'coordinate_volume_validation{sfx}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    assert result['status']=='passed','Coordinate-volume validation gate failed; stop before steps 3-6'

if __name__=='__main__':
    import argparse;p=argparse.ArgumentParser();p.add_argument('--space',choices=('fsaverage','native'),default='fsaverage');main(p.parse_args().space)
