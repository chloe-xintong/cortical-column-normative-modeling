"""Sample scanner-RAS coordinate volumes on each subject's native white surface (amendment d)."""
import argparse
import os
import subprocess
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'analysis_results/sampling_geometry_check/coordinate_validation'
M=pd.read_csv(ROOT/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')
SUBJECTS=list(pd.read_csv(ROOT/'analysis_results/sampling_geometry_check/subjects_20.csv').subject_id)
UNITS=[(s,h) for s in SUBJECTS for h in ('lh','rh')]

def main(unit):
    sid,hemi=UNITS[unit];row=M.loc[sid]
    folder=OUT/'native'/sid/hemi;folder.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['FREESURFER_HOME']='/home/apps/freesurfer'
    env['SUBJECTS_DIR']='/mnt/newStor/paros/paros_WORK/xintong/data/processed/t1_freesurfer'
    for name in 'xyz':
        mov=OUT/sid/f'scanner_ras_{name}.nii.gz';assert mov.is_file()
        for depth in range(21):
            target=folder/f'{name}_depth_{depth:02d}.mgh'
            if target.is_file() and target.stat().st_size>0:continue
            command=['/home/apps/freesurfer/bin/mri_vol2surf','--mov',str(mov),'--reg',str(row.transform_path),
                     '--srcsubject',sid,'--hemi',hemi,'--projfrac',f'{1-depth/20:.2f}','--interp','trilinear','--o',str(target)]
            with (folder/f'{name}_depth_{depth:02d}.log').open('w') as log:
                subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            assert target.stat().st_size>0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',type=int,choices=range(len(UNITS)),required=True)
    main(p.parse_args().unit)
