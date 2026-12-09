"""Sample coordinate volumes and MD through the original complete O2-FS flow."""
import argparse
import os
from pathlib import Path
import subprocess
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'analysis_results/sampling_geometry_check/coordinate_validation'
M=pd.read_csv(ROOT/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')
UNITS=[('D0184','lh'),('D0184','rh'),('D0086','lh'),('D0086','rh')]

def main(unit,space):
    sid,hemi=UNITS[unit];row=M.loc[sid]
    folder=(OUT/sid/hemi) if space=='fsaverage' else (OUT/'native'/sid/hemi);folder.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['FREESURFER_HOME']='/home/apps/freesurfer'
    env['SUBJECTS_DIR']='/mnt/newStor/paros/paros_WORK/xintong/data/processed/t1_freesurfer'
    for name in ('md','x','y','z'):
        mov=row.md_image if name=='md' else OUT/sid/f'scanner_ras_{name}.nii.gz'
        assert Path(mov).is_file()
        for depth in range(21):
            target=folder/f'{name}_depth_{depth:02d}.mgh'
            if target.is_file() and target.stat().st_size>0:continue
            command=['/home/apps/freesurfer/bin/mri_vol2surf','--mov',str(mov),'--reg',str(row.transform_path),
                     '--srcsubject',sid,'--hemi',hemi,*(['--trgsubject','fsaverage'] if space=='fsaverage' else []),
                     '--projfrac',f'{1-depth/20:.2f}','--interp','trilinear','--o',str(target)]
            with (folder/f'{name}_depth_{depth:02d}.log').open('w') as log:
                subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            assert target.stat().st_size>0
            print(sid,hemi,name,depth,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',type=int,choices=range(4),required=True)
    p.add_argument('--space',choices=('fsaverage','native'),default='fsaverage')
    a=p.parse_args();main(a.unit,a.space)
