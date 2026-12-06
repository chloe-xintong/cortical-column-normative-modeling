"""Per-participant V2 forward simulation on the DWI grid, sampled along the stored O3 columns.

Steps (records of 2026-12-05/06):
1. FAST PVE (CSF, GM, WM) on the conformed T1 grid -> DWI reference, stored bbregister transform, order 1
   (csf_pve/scripts/sample_pve_depth.resample_pve). S = f_CSF + f_GM + f_WM. Voxel support W: finite and S >= 0.5.
2. Signal, b = 800, fixed diffusivities (tissue_diffusivities.json):
   A (primary): sum_t f_t exp(-b D_t) / S.
   B (CSF completion): if 1 < S <= 1.01, fractions are divided by S first (S > 1.01 on W stops the run);
                       sum_t f_t exp(-b D_t) + (1 - S) exp(-b D_CSF).
3. Blur with the calibrated kernel (kernel_calibration.json: median of 18 individual kernels) on the DWI grid as
   normalized convolution G(x W) / G(W), defined where G(W) > 1e-6. Support (amendment b): A uses W; B uses W plus
   every voxel of the DWI brain mask dilated by 2 voxels that is outside W, set to pure CSF.
   'md' (primary): x = MD = -ln(signal)/b, blurred;   'signal' (sensitivity): x = signal, blurred, then MD.
4. Sample the blurred MD and S along the stored columns (sample_saved_columns: order 1, same coordinates as real MD).
   Samples with nonfinite values or sampled S < 0.5 are missing.
Null tests: (a) GM = 1, WM = CSF = 0 on W (both versions); (b) actual fractions, D_GM = D_WM = D_CSF = D_GM.
Output: outputs/v2_simulation/subjects/<sid>/<sid>_<stage>.npz with one (4687, 21) MD array per condition (mm^2/s,
node_index order) and the sampled S.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import binary_dilation, gaussian_filter

from common import (B, OUT, PVE, cohort, diffusivities, dwi_to_t1_voxel_matrix, git_hash, kernels, nodes,
                    resample_pve, sample_saved_columns, sha256)

K = 2.0 * np.sqrt(2 * np.log(2))


def conditions(stage):
    if stage == 'null':
        return [dict(name=f'null_{t}_{v}', null=t, version=v, fwhm='primary', dcsf='ventricle_median_primary', blur='md')
                for t in ('a', 'b') for v in ('A', 'B')]
    out = [dict(name=f'{v}_{f}_{d}_md', null=None, version=v, fwhm=f, dcsf=d, blur='md')
           for v in ('A', 'B') for f in ('primary', 'sensitivity') for d in ('ventricle_median_primary', 'fixed_3e-3')]
    out.append(dict(name='A_primary_ventricle_median_primary_signal', null=None, version='A', fwhm='primary',
                    dcsf='ventricle_median_primary', blur='signal'))
    return out


def normconv(x, w, sigma):
    num = gaussian_filter(np.where(w, x, 0.), sigma)
    den = gaussian_filter(w.astype(float), sigma)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 1e-6, num / den, np.nan)


def signal(f, cond, D):
    """f: (3, ...) CSF, GM, WM fractions on support; returns S_b/S_0."""
    d_csf = D['D_CSF'][cond['dcsf']]
    d = np.array([d_csf, D['D_GM'], D['D_WM']])
    if cond['null'] == 'a':
        f = np.stack([np.zeros_like(f[0]), np.ones_like(f[0]), np.zeros_like(f[0])])
    if cond['null'] == 'b':
        d = np.full(3, D['D_GM'])
        d_csf = D['D_GM']
    e = np.exp(-B * d)[:, None]
    s = f.sum(0)
    if cond['version'] == 'A':
        return (f * e).sum(0) / s
    if np.any(s > 1.01):
        raise AssertionError('fraction sum > 1.01 on support')
    over = s > 1
    f = np.where(over, f / np.where(over, s, 1), f)
    s = f.sum(0)
    return (f * e).sum(0) + (1 - s) * np.exp(-B * d_csf)


def run(row, stage, nd):
    D, kern = diffusivities(), kernels()
    sigma = {k: v / K for k, v in kern['kernel_fwhm_mm'].items()}
    matrix, shape = dwi_to_t1_voxel_matrix(Path(row.t1_nu), Path(row.transform_path), Path(row.md_image))
    f = np.stack([resample_pve(PVE / row.subject_id / f'{row.subject_id}_pve_{k}.nii.gz', matrix, shape) for k in range(3)]).astype(float)
    s = f.sum(0)
    w = np.isfinite(s) & (s >= .5)
    # Version B support (amendment b): every voxel of the dilated DWI brain mask (original + 2-voxel extension)
    # that is outside W is pure CSF and enters the blur (not only the extension ring).
    brain = np.asanyarray(nib.load(str(Path(row.md_image).parent / f'{row.subject_id}_corrected_mean_b0_brain_mask.nii.gz')).dataobj) > 0
    assert brain.shape == tuple(shape)
    dilated = binary_dilation(brain, iterations=2)
    csf_fill = dilated & ~w
    wb = w | csf_fill
    fb = f.copy()
    fb[:, csf_fill] = np.array([1., 0., 0.])[:, None]
    vols = {'S': s}
    for cond in conditions(stage):
        sup, ff = (w, f) if cond['version'] == 'A' else (wb, fb)
        sig = np.full(shape, np.nan)
        sig[sup] = signal(ff[:, sup], cond, D)
        sg = sigma[cond['fwhm']]
        if cond['blur'] == 'md':
            md = normconv(-np.log(sig) / B, sup, sg)
        else:
            md = -np.log(normconv(sig, sup, sg)) / B
        vols[cond['name']] = md
    out = {}
    for name, vol in vols.items():
        parts = []
        for hemi in ('lh', 'rh'):
            vid = nd.loc[nd.hemisphere.eq(hemi), 'fsaverage_vertex_id'].to_numpy(int)
            v, keep, vertex = sample_saved_columns(vol, Path(getattr(row, f'profile_{hemi}')))
            v = v.astype(float)
            v[~keep] = np.nan
            parts.append(v[vid])
        out[name] = np.concatenate(parts)
    svals = out.pop('S')
    for name in list(out):
        x = out[name]
        x[~(np.isfinite(svals) & (svals >= .5))] = np.nan
        out[name] = x.astype(np.float32)
    dest = OUT / 'subjects' / row.subject_id
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / f'{row.subject_id}_{stage}.npz', S=svals.astype(np.float32),
                        node_index=nd.node_index.to_numpy(), **out)
    (dest / f'{row.subject_id}_{stage}_metadata.json').write_text(json.dumps({
        'subject_id': row.subject_id, 'cohort_order': int(row.cohort_order), 'stage': stage,
        'conditions': conditions(stage), 'kernel_fwhm_mm': kern['kernel_fwhm_mm'], 'sigma_vox': sigma,
        'D': {k: D[k] for k in ('D_GM', 'D_WM', 'D_CSF')}, 'n_support_voxels': int(w.sum()), 'n_B_csf_fill_voxels': int(csf_fill.sum()), 'n_inside_mask_outside_W': int((brain & ~w).sum()), 'n_extension_ring_outside_W': int((dilated & ~brain & ~w).sum()),
        'n_voxel_S_gt_1': int((s[w] > 1).sum()), 'max_voxel_S': float(s[w].max()), 'git_hash': git_hash(),
        'source_sha256': sha256(__file__)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['null', 'formal'], required=True)
    ap.add_argument('--index', type=int, required=True)
    a = ap.parse_args()
    if a.stage == 'formal':
        chk = json.loads((OUT / 'null_tests.json').read_text())
        assert chk['all_passed'] is True, 'null tests have not passed'
    c = cohort()
    nd = nodes()
    assert np.array_equal(nd.node_index, np.arange(4687))
    h = nd.hemisphere.to_numpy()
    assert (h[:(h == 'lh').sum()] == 'lh').all() and (h[(h == 'lh').sum():] == 'rh').all()
    run(c.iloc[a.index], a.stage, nd)
    print('done', a.stage, c.subject_id.iloc[a.index], flush=True)


if __name__ == '__main__':
    main()
