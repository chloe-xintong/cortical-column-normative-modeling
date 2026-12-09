"""Fixed, age-invariant tissue diffusivities (PREREGISTRATION 5.1 step 1; V2_AMENDMENT_2026-12-06 section 4).

- D_GM  = exp(mean log MD over the 37 young CN, 4,517 mask nodes, depth indices 8-12), from the stored column profiles
          (same files and validity rule as depth_contrast_r9.read_columns).
- D_WM  = median over young CN of each participant's median MD in FreeSurfer aseg cerebral white matter (labels 2, 41).
- D_CSF = (primary) median over young CN of each participant's median MD in aseg lateral ventricles (labels 4, 43);
          (second version) 3.0e-3 mm^2/s.
aseg is mapped to the DWI grid with the stored DWI->T1 voxel matrix (nearest neighbour) and each mask is eroded by
one voxel (6-connectivity) on the DWI grid to limit partial volume. Only young CN are read. Output:
outputs/v2_simulation/tissue_diffusivities.json. Units: mm^2/s.
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, binary_erosion

from common import OUT, N_YOUNG, cohort, git_hash, nodes, sha256

COLUMNS = Path('/mnt/newStor/paros/paros_WORK/xintong/results/fsaverage_result/columns')
WM, VENT = (2, 41), (4, 43)


def mid_log_md(sid, nd):
    vals = []
    for hemi in ('lh', 'rh'):
        vid = nd.loc[nd.hemisphere.eq(hemi) & nd.in_mask, 'fsaverage_vertex_id'].to_numpy(int)
        with np.load(COLUMNS / sid / 'profiles' / f'{sid}_{hemi}_md_profiles.npz') as z:
            assert np.array_equal(z['fsaverage_vertex_id'], np.arange(len(z['fsaverage_vertex_id'])))
            prof = z['profiles'][vid].astype(float)
            ok = (z['column_valid'] & z['in_analysis_mask'])[vid]
        prof[~ok] = np.nan
        prof[~(np.isfinite(prof) & (prof > 0)).all(-1)] = np.nan
        vals.append(prof[:, 8:13])
    v = np.concatenate(vals)
    return np.log(v[np.isfinite(v)])


def tissue_medians(row):
    matrix, shape = dwi_to_t1(row)
    aseg = np.asarray(nib.load(str(Path(row.freesurfer_subject_dir) / 'mri/aseg.mgz')).dataobj)
    lab = affine_transform(aseg.astype(np.float32), matrix[:3, :3], matrix[:3, 3], output_shape=shape, order=0,
                           mode='constant', cval=0, prefilter=False)
    md = np.asarray(nib.load(row.md_image).dataobj, dtype=float)
    assert md.shape == tuple(shape)
    out = {}
    for name, labels in (('wm', WM), ('ventricle', VENT)):
        m = binary_erosion(np.isin(lab, labels)) & np.isfinite(md) & (md > 0)
        out[name] = float(np.median(md[m]))
        out[f'n_{name}'] = int(m.sum())
    return out


def dwi_to_t1(row):
    from common import dwi_to_t1_voxel_matrix
    return dwi_to_t1_voxel_matrix(Path(row.t1_nu), Path(row.transform_path), Path(row.md_image))


def main():
    c = cohort().iloc[:N_YOUNG]
    nd = nodes()
    logs, per = [], []
    for row in c.itertuples():
        logs.append(mid_log_md(row.subject_id, nd))
        per.append(dict(subject_id=row.subject_id, **tissue_medians(row)))
        print(row.subject_id, per[-1], flush=True)
    d_gm = float(np.exp(np.mean([x.mean() for x in logs])))
    pooled = float(np.exp(np.concatenate(logs).mean()))
    wm = float(np.median([p['wm'] for p in per]))
    vent = float(np.median([p['ventricle'] for p in per]))
    res = {'units': 'mm^2/s', 'b': 800.0, 'D_GM': d_gm, 'D_WM': wm,
           'D_CSF': {'ventricle_median_primary': vent, 'fixed_3e-3': 3.0e-3},
           'D_GM_definition': 'exp(mean over 37 young of participant mean log MD, 4,517 nodes, depth idx 8-12)',
           'D_GM_pooled_sample_check': pooled,
           'D_WM_definition': 'median over young of participant median MD, aseg 2/41, NN to DWI grid, eroded 1 voxel',
           'D_CSF_definition': 'median over young of participant median MD, aseg 4/43, NN to DWI grid, eroded 1 voxel',
           'per_young_participant': per, 'n_young': len(c), 'git_hash': git_hash(),
           'source_sha256': sha256(__file__), 'node_mask_sha256': sha256(nd.attrs.get('path', OUT.parent / 'depth_contrast_r9/node_mask.csv'))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'tissue_diffusivities.json').write_text(json.dumps(res, indent=1))
    print({k: res[k] for k in ('D_GM', 'D_WM', 'D_CSF')})


if __name__ == '__main__':
    main()
