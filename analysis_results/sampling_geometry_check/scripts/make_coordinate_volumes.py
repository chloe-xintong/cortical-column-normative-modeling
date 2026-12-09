"""Build full-field scanner-RAS coordinate NIfTIs on the MD voxel grid."""
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'analysis_results/sampling_geometry_check/coordinate_validation'
M=pd.read_csv(ROOT/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')

import sys
SUBJECTS=pd.read_csv(ROOT/'analysis_results/sampling_geometry_check/subjects_20.csv').subject_id if '--all20' in sys.argv else ('D0184','D0086')
for sid in SUBJECTS:
    image=nib.load(M.loc[sid,'md_image'])
    shape=image.shape[:3]
    assert len(shape)==3
    affine=image.affine
    grid=[np.arange(n,dtype=np.float32) for n in shape]
    folder=OUT/sid;folder.mkdir(parents=True,exist_ok=True)
    for axis,name in enumerate('xyz'):
        values=(affine[axis,0]*grid[0][:,None,None]
               +affine[axis,1]*grid[1][None,:,None]
               +affine[axis,2]*grid[2][None,None,:]
               +affine[axis,3]).astype(np.float32)
        path=folder/f'scanner_ras_{name}.nii.gz'
        if path.is_file():continue
        nib.save(nib.Nifti1Image(values,affine,image.header),path)
        print(sid,name,shape,path,flush=True)
