"""Run original O2-FS mri_vol2surf parameters on native surfaces for validation."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[3]
OUT=REPO/'analysis_results/sampling_geometry_check/native_validation'
MANIFEST=REPO/'analysis_results/csf_pve/outputs/subject_manifest_327.csv'
UNITS=[('D0184','lh'),('D0184','rh'),('D0086','lh'),('D0086','rh')]


def main(unit):
    sid,hemi=UNITS[unit]
    row=pd.read_csv(MANIFEST).set_index('subject_id').loc[sid]
    folder=OUT/sid/hemi;folder.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env['FREESURFER_HOME']='/home/apps/freesurfer'
    env['SUBJECTS_DIR']='/mnt/newStor/paros/paros_WORK/xintong/data/processed/t1_freesurfer'
    binary='/home/apps/freesurfer/bin/mri_vol2surf'
    records=[]
    for k,depth in enumerate(np.linspace(0,1,21)):
        target=folder/f'depth_{k:02d}.mgh'
        cmd=[binary,'--mov',str(row.md_image),'--reg',str(row.transform_path),
             '--srcsubject',sid,'--hemi',hemi,'--trgsubject',sid,
             '--projfrac',f'{1-depth:.2f}','--interp','trilinear','--o',str(target)]
        if not target.exists():
            with (folder/f'depth_{k:02d}.log').open('w') as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert target.stat().st_size>0
        records.append(dict(depth_index=k,projfrac=float(1-depth),output=str(target),command=cmd))
        print(f'{sid} {hemi} {k}/20',flush=True)
    (folder/'manifest.json').write_text(json.dumps(dict(subject_id=sid,hemisphere=hemi,records=records),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',type=int,choices=range(4),required=True)
    main(p.parse_args().unit)
