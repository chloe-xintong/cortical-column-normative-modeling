"""Prepare all 21-depth scale features; log is always before parcel pooling."""
import json
import time
import warnings

import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd

from common import ROOT, REPO, FEATURE, PROFILES, INPUTS, CONFIG, cohort, digest


def main():
    start = time.time()
    INPUTS.mkdir(parents=True, exist_ok=True)
    c = cohort()
    assert len(c) == 196 and not c.subject_id.duplicated().any()
    c.to_csv(INPUTS/'cohort.csv',index=False)
    sources = [CONFIG, REPO/'analysis_results/representation_step1/outputs/inputs/cohort.csv']
    # Reuse immutable original MD matrices; write only newly derived log matrices.
    for scale in ['ico3','ico4','ico5','fsaverage']:
        source = FEATURE/'matrices'/f'X_{"fsaverage_full" if scale=="fsaverage" else scale}_md.npy'
        sources.append(source)
        raw = np.load(source,mmap_mode='r')
        link = INPUTS/f'{scale}_raw.npy'
        if not link.exists(): link.symlink_to(source)
        final = INPUTS/f'{scale}_log.npy'
        if not final.exists():
            temp = INPUTS/f'{scale}_log.building.npy'
            logged = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float64, shape=raw.shape)
            for i in range(len(c)):
                values = np.asarray(raw[i],dtype=float)
                if np.any(np.isfinite(values) & (values <= 0)): raise ValueError('Nonpositive MD')
                logged[i] = np.log(values)
            logged.flush(); del logged
            temp.rename(final)
        print('prepared',scale,flush=True)
    annotations = {}
    for n in [100,200,400]:
        for hemi in ['lh','rh']:
            path = ROOT/'atlas'/f'{hemi}.Schaefer2018_{n}Parcels_7Networks_order.annot'
            sources.append(path)
            labels, _, names = fsio.read_annot(path)
            assert len(labels)==163842 and len(names)==n//2+1
            annotations[(n,hemi)] = (labels, names)
    dk_keys = pd.read_csv(FEATURE/'feature_metadata/features_regional_profile.csv').drop_duplicates(['hemisphere','dk_label_id'])
    arrays = {(s,t):np.full((196,68 if s=='DK' else int(s[8:]),21),np.nan)
              for s in ['DK','Schaefer100','Schaefer200','Schaefer400'] for t in ['raw','log']}
    masks, coverage, regions = {}, [], []
    for i,sid in enumerate(c.subject_id):
        for hemi in ['lh','rh']:
            path = PROFILES/sid/'profiles'/f'{sid}_{hemi}_md_profiles.npz'
            sources.append(path)
            with np.load(path) as z:
                raw = z['profiles'].astype(float)
                mask = z['in_analysis_mask'].astype(bool)
                valid = mask & z['column_valid'].astype(bool)
                dk = z['template_label_id']
                assert np.array_equal(z['fsaverage_vertex_id'],np.arange(163842))
                assert np.allclose(z['depth_fractions'],np.linspace(0,1,21))
            if hemi in masks: np.testing.assert_array_equal(mask,masks[hemi])
            masks[hemi] = mask
            if np.any(np.isfinite(raw[valid]) & (raw[valid]<=0)): raise ValueError('Nonpositive MD')
            raw[~valid] = np.nan
            logged = np.log(raw)
            for scale in ['DK','Schaefer100','Schaefer200','Schaefer400']:
                if scale=='DK':
                    groups = [(j,int(row.dk_label_id),str(row.dk_label_name),dk) for j,row in enumerate(dk_keys.itertuples()) if row.hemisphere==hemi]
                else:
                    n = int(scale[8:]); labels,names = annotations[(n,hemi)]
                    offset = 0 if hemi=='lh' else n//2
                    groups = [(offset+q-1,q,names[q].decode(),labels) for q in range(1,len(names))]
                for j,label,name,labels in groups:
                    fixed = mask & (labels==label)
                    keep = fixed & valid
                    if not fixed.any(): raise ValueError(f'Empty parcel {scale} {hemi} {label}')
                    if i==0: regions.append(dict(scale=scale,region_index=j,hemisphere=hemi,label=label,name=name,n_mask_vertices=int(fixed.sum())))
                    coverage.append(dict(subject_id=sid,scale=scale,region_index=j,n_mask_vertices=int(fixed.sum()),n_valid_columns=int(keep.sum())))
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning)
                        for t,md in [('raw',raw),('log',logged)]:
                            arrays[(scale,t)][i,j] = np.nanmean(md[keep],axis=0)
        if i%10==0: print(f'parcels {i+1}/196 elapsed={time.time()-start:.1f}s',flush=True)
    for (s,t),a in arrays.items():
        np.save(INPUTS/f'{s}_{t}.npy',a.reshape(196,-1))
    # Exact DK and ico4 log reproduction anchors this pipeline to the current framework.
    reference = REPO/'analysis_results/representation_step1/outputs/inputs'
    np.testing.assert_allclose(arrays[('DK','log')],np.load(reference/'regional_log_profiles.npy'),atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(np.load(INPUTS/'ico4_log.npy'),np.load(reference/'column_log_profiles.npy').reshape(196,-1),atol=1e-12,equal_nan=True)
    pd.DataFrame(coverage).to_csv(INPUTS/'parcel_coverage.csv',index=False)
    pd.DataFrame(regions).to_csv(INPUTS/'parcel_order.csv',index=False)
    # Hash sources and derived designs once, not once per array task.
    meta={'status':'complete','config_sha256':digest(CONFIG),'input_sha256':{str(p):digest(p) for p in sources},
          'matrix_sha256':{p.name:digest(p) for p in INPUTS.glob('*.npy')},'elapsed_seconds':time.time()-start}
    (INPUTS/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
