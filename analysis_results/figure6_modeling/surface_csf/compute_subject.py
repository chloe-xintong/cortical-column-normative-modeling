"""B1/B2 per participant: surface-based CSF fraction on the DWI grid, blurred, sampled along the O3 columns.
Rules: SURFACE_CSF_2026-12-06.md. Output: outputs/surface_csf/subjects/<id>.npz (csf: 4,687 nodes x 21 depths).
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fsio
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v2sim'))
from common import FM, cohort, dwi_to_t1_voxel_matrix, git_hash, kernels, nodes, sample_saved_columns, sha256  # noqa: E402

OUT = FM / 'outputs/surface_csf'
SUB = 4                      # 4 x 4 x 4 sub-samples per 1 mm DWI voxel (0.25 mm)
NEAR_MM = 2.0                # normal-sign rule within this distance of pial; aseg rule beyond
COMPUTE_MM = 4.0             # DWI voxels whose centre is within this distance of pial get sub-sampled
NONCEREBRAL = [7, 8, 46, 47, 16, 28, 60, 85]
OUTSIDE_LABELS = [0, 24]
K = 2.0 * np.sqrt(2 * np.log(2))


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n


def run(row, nd):
    sid = row.subject_id
    fsdir = Path(row.freesurfer_subject_dir)
    matrix, shape = dwi_to_t1_voxel_matrix(Path(row.t1_nu), Path(row.transform_path), Path(row.md_image))
    t1 = nib.load(str(row.t1_nu))
    tkr = t1.header.get_vox2ras_tkr()
    aseg = np.asarray(nib.load(str(fsdir / 'mri/aseg.mgz')).dataobj).astype(np.int32)
    bmask = np.asarray(nib.load(str(fsdir / 'mri/brainmask.mgz')).dataobj) > 0
    assert aseg.shape == bmask.shape == t1.shape[:3]
    verts, norms = [], []
    for h in ('lh', 'rh'):
        v, f = fsio.read_geometry(str(fsdir / f'surf/{h}.pial'))
        n = vertex_normals(v, f)
        w, _ = fsio.read_geometry(str(fsdir / f'surf/{h}.white'))
        assert np.mean(np.sum((v - w) * n, 1) > 0) > .85, f'{h}.pial normals not outward'   # pial lies outward of white
        verts.append(v); norms.append(n)
    verts, norms = np.concatenate(verts), np.concatenate(norms)
    tree = cKDTree(verts)
    dwi2ras = tkr @ matrix                                       # DWI voxel (0-based) -> tkr RAS
    ras2t1 = np.linalg.inv(tkr)

    def label_lookup(ras):
        ijk = np.rint(ras @ ras2t1[:3, :3].T + ras2t1[:3, 3]).astype(int)
        inb = ((ijk >= 0) & (ijk < np.array(aseg.shape))).all(1)
        lab = np.zeros(len(ras), np.int32); bm = np.zeros(len(ras), bool)
        lab[inb] = aseg[tuple(ijk[inb].T)]; bm[inb] = bmask[tuple(ijk[inb].T)]
        return lab, bm

    def indicator(ras):
        d, k = tree.query(ras, workers=2)
        lab, bm = label_lookup(ras)
        near = d <= NEAR_MM
        outside = np.where(near, np.sum((ras - verts[k]) * norms[k], 1) > 0, np.isin(lab, OUTSIDE_LABELS))
        return outside & bm & ~np.isin(lab, NONCEREBRAL), d

    grid = np.indices(shape).reshape(3, -1).T.astype(float)
    centres = grid @ dwi2ras[:3, :3].T + dwi2ras[:3, 3]
    frac, dist = indicator(centres)
    frac = frac.astype(np.float32)
    comp = np.flatnonzero(dist <= COMPUTE_MM)
    off = (np.stack(np.meshgrid(*[np.arange(SUB)] * 3, indexing='ij'), -1).reshape(-1, 3) + .5) / SUB - .5
    for s in range(0, len(comp), 20000):
        ix = comp[s:s + 20000]
        pts = (grid[ix][:, None, :] + off[None]).reshape(-1, 3)
        ind, _ = indicator(pts @ dwi2ras[:3, :3].T + dwi2ras[:3, 3])
        frac[ix] = ind.reshape(len(ix), -1).mean(1)
    vol = frac.reshape(shape)
    fwhm = kernels()['kernel_fwhm_mm']['primary']
    blurred = gaussian_filter(vol.astype(float), fwhm / K)
    out, keep_all = [], []
    for h in ('lh', 'rh'):
        vid = nd.loc[nd.hemisphere.eq(h), 'fsaverage_vertex_id'].to_numpy(int)
        v, keep, _ = sample_saved_columns(blurred, Path(getattr(row, f'profile_{h}')))
        v = v.astype(float); v[~keep] = np.nan
        out.append(v[vid]); keep_all.append(keep[vid])
    csf = np.concatenate(out).astype(np.float32)
    dest = OUT / 'subjects'; dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / f'{sid}.npz', csf=csf, valid_geometry=np.concatenate(keep_all),
                        node_index=nd.node_index.to_numpy())
    (dest / f'{sid}_metadata.json').write_text(json.dumps({
        'subject_id': sid, 'cohort_order': int(row.cohort_order), 'dwi_shape': list(shape), 'subsamples_per_axis': SUB,
        'near_mm': NEAR_MM, 'compute_mm': COMPUTE_MM, 'n_subsampled_voxels': int(len(comp)),
        'kernel_fwhm_mm': fwhm, 'sigma_vox': fwhm / K, 'noncerebral_labels': NONCEREBRAL,
        'mean_unblurred_fraction_subsampled_voxels': float(frac[comp].mean()),
        'git_hash': git_hash(), 'source_sha256': sha256(__file__)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, required=True)
    a = ap.parse_args()
    c = cohort()
    nd = nodes()
    assert np.array_equal(nd.node_index, np.arange(4687))
    run(c.iloc[a.index], nd)
    print('done', c.subject_id.iloc[a.index], flush=True)


if __name__ == '__main__':
    main()
