"""Compare reconstructed FreeSurfer-normal samples with native mri_vol2surf."""
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

REPO=Path(__file__).resolve().parents[3]
OUT=REPO/'analysis_results/sampling_geometry_check'
sys.path.insert(0,str(REPO/'04_profile_sampling'))
from transform_t1_columns_to_dwi import load_transform_matrix,load_dwi_geometry,transform_points_to_dwi


def vertex_normals(vertices,faces):
    # FreeSurfer's documented convention: normalized mean of adjacent
    # face-normal unit vectors, with face orientation from the white mesh.
    tri=vertices[faces]
    face=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norm=np.linalg.norm(face,axis=1)
    assert (norm>0).all()
    face/=norm[:,None]
    out=np.zeros_like(vertices,dtype=float)
    for corner in range(3):np.add.at(out,faces[:,corner],face)
    out/=np.linalg.norm(out,axis=1)[:,None]
    return out


def main():
    manifest=pd.read_csv(REPO/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')
    rows=[];overall=0.
    for sid in ['D0184','D0086']:
        m=manifest.loc[sid]
        volume=nib.load(m.md_image).get_fdata(dtype=np.float64)
        reg=load_transform_matrix(m.transform_path)
        _,mov=load_dwi_geometry(m.md_image)
        for hemi in ['lh','rh']:
            surf=str(m.freesurfer_subject_dir)+'/surf/'+hemi
            white,faces=fs.read_geometry(surf+'.white')
            thick=fs.read_morph_data(surf+'.thickness')
            normals=vertex_normals(white,faces)
            folder=OUT/'native_validation'/sid/hemi
            assert (folder/'manifest.json').is_file(),f'Incomplete native mri_vol2surf: {sid} {hemi}'
            for depth in range(21):
                frac=1-depth/20
                points=white+frac*thick[:,None]*normals
                coords=transform_points_to_dwi(points,reg,mov)-1
                bounds=((coords>=0)&(coords<=np.array(volume.shape)-1)).all(1)
                sampled=np.full(len(white),np.nan)
                sampled[bounds]=map_coordinates(volume,coords[bounds].T,order=1,mode='nearest')
                actual=np.asarray(nib.load(folder/f'depth_{depth:02d}.mgh').dataobj).reshape(-1)
                assert len(actual)==len(white)
                keep=bounds&np.isfinite(sampled)&np.isfinite(actual)&(abs(actual)>1e-12)
                assert keep.sum()>100000
                rel=abs(sampled[keep]-actual[keep])/abs(actual[keep])
                maximum=float(np.max(rel));overall=max(overall,maximum)
                rows.append(dict(subject_id=sid,hemisphere=hemi,depth_index=depth,
                                 n_compared=int(keep.sum()),max_relative_difference=maximum,
                                 median_relative_difference=float(np.median(rel))))
                print(f'{sid} {hemi} depth={depth} max_rel={maximum:.6g}',flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'native_coordinate_validation_by_depth.csv',index=False)
    result=dict(status='passed' if overall<1e-4 else 'failed',n_subjects=2,
                n_subject_hemispheres=4,n_depths=21,max_relative_difference=overall,
                threshold=1e-4,source_binary='mri_vol2surf',native_output_job=378151)
    (OUT/'vol2surf_coordinate_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    assert overall<1e-4,'Native O2-FS coordinate reconstruction failed'

if __name__=='__main__':main()
