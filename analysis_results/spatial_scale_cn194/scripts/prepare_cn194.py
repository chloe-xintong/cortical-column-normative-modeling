"""Subset only subject-independent source features; fit nothing before CV."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, REPO, INPUTS, CONFIG, SCALES, digest


def main():
    started=time.time()
    source=REPO/'analysis_results/spatial_scale_unified/outputs/inputs'
    INPUTS.mkdir(parents=True,exist_ok=True)
    c=pd.read_csv(source/'cohort.csv')
    keep=np.flatnonzero(~c.subject_id.isin(['D0271','D0285']))
    assert len(c)==196 and len(keep)==194
    filtered=c.iloc[keep].copy()
    filtered.insert(0,'source_row_index',keep)
    filtered['row_index']=np.arange(194)
    filtered.to_csv(INPUTS/'cohort.csv',index=False)
    c[c.subject_id.isin(['D0271','D0285'])].assign(exclusion_reason='source_image_structural_abnormality').to_csv(INPUTS/'exclusions.csv',index=False)
    original=json.loads((source/'run_metadata.json').read_text())
    hashes={};sources={}
    for scale in SCALES:
        for trans in ['log','raw']:
            name=f'{scale}_{trans}.npy';path=source/name
            actual=digest(path)
            assert actual==original['matrix_sha256'][name]
            sources[str(path)]=actual
            x=np.load(path,mmap_mode='r')
            final=INPUTS/name
            tmp=INPUTS/f'{scale}_{trans}.building.npy'
            if final.exists():raise FileExistsError(final)
            y=np.lib.format.open_memmap(tmp,mode='w+',dtype=x.dtype,shape=(194,x.shape[1]))
            for j,i in enumerate(keep):
                y[j]=x[i]
            y.flush();del y
            tmp.rename(final)
            # Exact values, NaN placement and row order checked for every feature.
            y=np.load(final,mmap_mode='r')
            for j,i in enumerate(keep):
                assert np.array_equal(y[j],x[i],equal_nan=True)
            hashes[name]=digest(final)
            print(f'{scale} {trans} prepared n=194 elapsed={time.time()-started:.1f}s',flush=True)
    meta={'status':'complete','n_subjects':194,'excluded_subjects':['D0271','D0285'],
          'config_sha256':digest(CONFIG),'source_manifest_sha256':digest(source/'run_metadata.json'),
          'source_matrix_sha256':sources,'matrix_sha256':hashes,
          'cohort_sha256':digest(INPUTS/'cohort.csv'),'elapsed_seconds':time.time()-started,
          'note':'Only subject-independent sampling/parcel pooling reused; every fold-local fit and model is refitted.'}
    (INPUTS/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
