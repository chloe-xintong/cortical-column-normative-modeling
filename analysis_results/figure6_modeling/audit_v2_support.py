"""Audit frozen V2 PVE support and algebraic nulls before formal simulation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'analysis_results/csf_pve'
OUT = REPO / 'analysis_results/figure6_modeling/outputs/v2_support_audit'
PVE = ROOT / 'outputs/depth_pve/primary_cn193'
MASK = REPO / 'analysis_results/figure6_modeling/outputs/depth_contrast_r9/node_mask.csv'


def main():
    manifest = pd.read_csv(ROOT / 'primary_cn193_manifest.csv').sort_values('cohort_order')
    assert len(manifest) == 193 and np.array_equal(manifest.cohort_order, np.arange(193))
    nodes = pd.read_csv(MASK).sort_values('node_index')
    nodes = nodes[nodes.in_mask.astype(bool)]
    assert len(nodes) == 4517
    n = len(manifest)
    sums = np.empty((n, len(nodes), 21), dtype=np.float32)
    valid = np.empty(sums.shape, dtype=bool)
    high = 0
    for i, row in enumerate(manifest.itertuples()):
        sid = row.subject_id
        meta = json.loads((PVE/sid/'metadata.json').read_text())
        assert meta['subject_id'] == sid and meta['cohort_order'] == i and meta['cohort_n'] == n
        for hemi in ['lh','rh']:
            sel = nodes.hemisphere.eq(hemi).to_numpy()
            vertices = nodes.loc[sel,'fsaverage_vertex_id'].to_numpy(int)
            with np.load(PVE/sid/f'{sid}_{hemi}_pve_depth.npz') as z:
                assert np.array_equal(z['fsaverage_vertex_id'],np.arange(163842))
                f = z['pve'][vertices].astype(np.float64)
                geo = z['valid_geometry'][vertices].astype(bool)
            s = f.sum(axis=-1)
            good = geo & np.isfinite(f).all(axis=-1)
            assert np.all((f[good]>=-1e-5)&(f[good]<=1+1e-5))
            high += int(np.count_nonzero(good & (s>1)))
            if np.any(good & (s>1.01)):
                raise AssertionError(f'{sid} {hemi}: fraction sum >1.01')
            sums[i,sel] = s
            valid[i,sel] = good
        if i%20==0: print(f'audited {i+1}/{n}',flush=True)
    group = np.where(manifest.cohort_order < 37,'young_cn','older_cn')
    rows=[]
    for name in ['young_cn','older_cn']:
        for depth in range(21):
            selected = valid[group==name,:,depth]
            vals=sums[group==name,:,depth][selected]
            assert len(vals)
            rows.append(dict(group=name,depth_index=depth,n_valid_geometry=len(vals),median_fraction_sum=float(np.median(vals)),
                             fraction_sum_below_0_5=float(np.mean(vals<.5)),n_excluded_below_0_5=int(np.count_nonzero(vals<.5))))
    support=valid & (sums>=.5)
    # The signal formulas must return the common diffusivity exactly on the
    # retained support. This checks the sampled-fraction algebra, not the
    # still-required T1-grid, blur and DWI-resampling null gates.
    d=.0008;b=800.
    err={}
    for version in ['A','B']:
        for null in ['unit_GM','equal_diffusivity']:
            fsum=np.ones_like(sums) if null=='unit_GM' else sums
            effective=np.minimum(fsum,1) if version=='B' else fsum
            signal=np.exp(-b*d)*(effective/effective if version=='A' else effective+1-effective)
            md=-np.log(signal[support])/b
            err[f'{version}_{null}_max_MD_error']=float(np.max(np.abs(md-d)))
            assert err[f'{version}_{null}_max_MD_error']<1e-8
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'fraction_sum_by_depth_group.csv',index=False)
    metadata=dict(status='sampled_fraction_audit_only',amendment_commit='732314d',
                  formal_t1_to_dwi_nulls_passed=False,n_subjects=n,n_nodes=len(nodes),n_depths=21,
                  n_valid_geometry=int(valid.sum()),n_retained=int(support.sum()),
                  n_excluded_below_0_5=int((valid & ~support).sum()),
                  excluded_fraction_of_valid_geometry=float((valid & ~support).sum()/valid.sum()),
                  n_fraction_sum_above_1=int(high),**err)
    (OUT/'audit_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(metadata)

if __name__=='__main__':main()
