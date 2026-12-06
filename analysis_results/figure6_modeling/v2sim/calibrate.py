"""Calibrate the added Gaussian kernel (V2 implementation record item 3; FWHM amendment).

White noise N(0, 1) on the conformed T1 grid -> same T1->DWI resampling as the simulation (order 1) -> candidate
Gaussian blur on the DWI grid (sigma = FWHM_kernel / 2.3548 voxels; DWI voxels are 1 mm isotropic) -> AFNI
`3dFWHMx -ShowMeClassicFWHM -acf` within the rasterized O3 cortical ribbon inside the DWI brain mask, i.e. the
measurement of analysis_results/figure4/scripts/audit_dwi_psf_basis.py (parse_fwhmx, cortical_mask reused).
Participants: the 30 fixed Figure 4 FWHM participants that are in the 193-CN roster. For each kernel FWHM on a grid,
take the median effective FWHM over participants; per V2_AMENDMENT_2026-12-06b, each participant's kernel for each target
(2.12 mm primary, 1.69 mm sensitivity) is found by linear interpolation of their own grid; the median of the
individual kernels is used for everyone and verified by a direct run (spread of individual kernels reported).
Output: outputs/v2_simulation/kernel_calibration.json and kernel_calibration_grid.csv.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from common import AFNI, OUT, REPO, cohort, dwi_to_t1_voxel_matrix, git_hash, sha256

sys.path.insert(0, str(REPO / 'analysis_results/figure4/scripts'))
from audit_dwi_psf_basis import cortical_mask, parse_fwhmx  # noqa: E402

SEL = REPO / 'analysis_results/figure4/audits/psf_basis/empirical_fwhm_selected_subjects.csv'
TARGETS = {'primary': 2.12, 'sensitivity': 1.69}
GRID = np.round(np.arange(0, 2.21, .1), 2)
SEED = 20261206
K = 2.0 * np.sqrt(2 * np.log(2))


def fwhmx(vol, mask, affine, tmp, tag):
    img, msk = tmp / f'{tag}.nii.gz', tmp / f'{tag}_mask.nii.gz'
    nib.save(nib.Nifti1Image(vol.astype(np.float32), affine), str(img))
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), str(msk))
    r = subprocess.run([str(AFNI / '3dFWHMx'), '-mask', str(msk), '-ShowMeClassicFWHM', '-acf', str(tmp / f'{tag}_acf'),
                        '-input', str(img)], check=True, capture_output=True, text=True, cwd=tmp)
    return parse_fwhmx(r.stdout)['acf_effective_fwhm_mm']


def subject(row, grid, seed):
    matrix, shape = dwi_to_t1_voxel_matrix(Path(row.t1_nu), Path(row.transform_path), Path(row.md_image))
    ref = nib.load(row.md_image)
    brain = np.asanyarray(nib.load(str(Path(row.md_image).parent / f'{row.subject_id}_corrected_mean_b0_brain_mask.nii.gz')).dataobj) > 0
    mask = cortical_mask(pd.Series(row._asdict()), brain.shape) & brain
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(prefix='v2cal_') as t:
        t = Path(t)
        noise_t1 = t / 'noise_t1.nii.gz'
        nib.save(nib.Nifti1Image(rng.standard_normal((256, 256, 256)).astype(np.float32), np.eye(4)), str(noise_t1))
        noise = resample_noise(noise_t1, matrix, shape)
        rows = []
        for f in grid:
            vol = gaussian_filter(noise, f / K) if f > 0 else noise
            rows.append(dict(subject_id=row.subject_id, kernel_fwhm_mm=float(f), effective_fwhm_mm=fwhmx(vol, mask, ref.affine, t, 'v')))
    return rows


def resample_noise(path, matrix, shape):
    # resample_pve asserts the [0, 1] range of PVE maps; same affine_transform call without that check.
    from scipy.ndimage import affine_transform
    data = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    return affine_transform(data, matrix[:3, :3], matrix[:3, 3], output_shape=shape, order=1, mode='constant', cval=0,
                            prefilter=False, output=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['grid', 'verify'], required=True)
    a = ap.parse_args()
    c = cohort()
    sel = pd.read_csv(SEL, dtype={'subject_id': str}).subject_id
    rows_c = c[c.subject_id.isin(sel)].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == 'grid':
        res = []
        for i, row in enumerate(rows_c.itertuples()):
            res += subject(row, GRID, SEED + i)
            print(row.subject_id, flush=True)
        g = pd.DataFrame(res)
        g.to_csv(OUT / 'kernel_calibration_grid.csv', index=False)
        med = g.groupby('kernel_fwhm_mm').effective_fwhm_mm.median()
        print(med.to_string())
        cal = {k: float(np.interp(v, med.to_numpy(), med.index.to_numpy())) if med.min() <= v <= med.max() else None
               for k, v in TARGETS.items()}
        (OUT / 'kernel_calibration.json').write_text(json.dumps({
            'targets_effective_fwhm_mm': TARGETS, 'kernel_fwhm_mm_interpolated': cal,
            'resampling_only_median_effective_fwhm_mm': float(med.iloc[0]), 'n_participants': len(rows_c),
            'participants': rows_c.subject_id.tolist(), 'grid_kernel_fwhm_mm': GRID.tolist(), 'seed': SEED,
            'measurement': '3dFWHMx -ShowMeClassicFWHM -acf, O3 ribbon & DWI brain mask (figure4 audit)',
            'git_hash': git_hash(), 'source_sha256': sha256(__file__)}, indent=1))
    else:
        g = pd.read_csv(OUT / 'kernel_calibration_grid.csv', dtype={'subject_id': str})
        meta = json.loads((OUT / 'kernel_calibration.json').read_text())
        indiv, kern, spread = {}, {}, {}
        for k, v in TARGETS.items():
            per = {}
            for sid, q in g.groupby('subject_id'):
                # Small kernels sit on a flat plateau (resampling-only FWHM, AFNI noise in the 4th decimal), so the
                # curve is only checked and interpolated on the bracketing pair of grid points around the target.
                q = q.sort_values('kernel_fwhm_mm')
                e, k_ = q.effective_fwhm_mm.to_numpy(), q.kernel_fwhm_mm.to_numpy()
                j = int(np.argmax(e >= v))
                assert e[j] >= v and j > 0 and e[j - 1] < v and np.all(np.diff(e[j - 1:]) > 0), sid
                per[sid] = float(k_[j - 1] + (v - e[j - 1]) * (k_[j] - k_[j - 1]) / (e[j] - e[j - 1]))
            x = np.array(list(per.values()))
            indiv[k], kern[k] = per, float(np.median(x))
            spread[k] = {'min': float(x.min()), 'q25': float(np.quantile(x, .25)), 'median': float(np.median(x)),
                         'q75': float(np.quantile(x, .75)), 'max': float(x.max()), 'sd': float(x.std(ddof=1))}
        meta.update(kernel_rule='median of individual calibrated kernels (V2_AMENDMENT_2026-12-06b)',
                    kernel_fwhm_mm=kern, individual_kernel_fwhm_mm=indiv, individual_kernel_spread=spread)
        ver = {}
        for k, f in kern.items():
            res = []
            for i, row in enumerate(rows_c.itertuples()):
                res += subject(row, [f], SEED + 1000 + i)
            e = pd.DataFrame(res).effective_fwhm_mm
            ver[k] = {'kernel_fwhm_mm': f, 'target_mm': TARGETS[k], 'median_effective_fwhm_mm': float(e.median()),
                      'min': float(e.min()), 'max': float(e.max()), 'per_participant': res}
            print(k, f, ver[k]['median_effective_fwhm_mm'], spread[k], flush=True)
        meta['verification'] = ver
        (OUT / 'kernel_calibration.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
