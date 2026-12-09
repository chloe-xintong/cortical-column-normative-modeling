"""Steps 3-5 (amendment d): endpoint error, ribbon containment and blurred purity
at each method's own native sampling points, per subject.

O2-FS: native-surface mri_vol2surf samples of scanner-RAS coordinate volumes
(no --trgsubject), every subject cortex vertex. O3: actual column points of
all valid fsaverage columns. All geometry is evaluated in subject T1 tkRAS.
Curvature: subject ?h.curv (O3: barycentric interpolation with the stored
column-construction weights). Bins: per subject-hemisphere thresholds from
that subject's native cortex vertices, applied to both methods.
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'analysis_results/sampling_geometry_check'
COORD = OUT / 'coordinate_validation/native'
sys.path.insert(0, str(ROOT / '04_profile_sampling'))
from transform_t1_columns_to_dwi import load_transform_matrix, load_dwi_geometry, transform_points_to_dwi  # noqa: E402

M = pd.read_csv(ROOT / 'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id')
EXCLUDED = {'unknown', 'corpuscallosum', 'medial_wall', 'medialwall', 'background+freesurfer_defined_medial_wall'}
BIN_EDGES = [.2, .4, .6, .8, .9, .99]
BIN_SUFFIX = ['0-20', '20-40', '40-60', '60-80', '80-90', '90-99', '99-100']
# FreeSurfer ?h.curv: positive = sulcal (fundus), negative = gyral (crown).
BIN_NAMES = [f'sulcal_pos_{s}' for s in BIN_SUFFIX] + [f'gyral_neg_{s}' for s in BIN_SUFFIX]
CSF_LABELS = [4, 5, 14, 15, 24, 43, 44, 72]
FWHMS = (2.12, 1.69)
RIBBON_CLASSES = ['gm_same_hemi', 'gm_other_hemi', 'wm', 'outside_gm']


def cortex_mask(fsdir, hemi):
    labels, _, names = fs.read_annot(str(fsdir / 'label' / f'{hemi}.aparc.annot'))
    names = np.array([n.decode().lower().replace('-', '_').replace(' ', '_') for n in names])
    out = np.ones(len(labels), bool)
    out[labels < 0] = False
    ok = labels >= 0
    out[ok] = ~np.isin(names[labels[ok]], list(EXCLUDED))
    return out


def bin_thresholds(curv):
    pos, neg = curv[curv >= 0], -curv[curv < 0]
    return np.quantile(pos, BIN_EDGES), np.quantile(neg, BIN_EDGES)


def assign_bins(curv, thresholds):
    out = np.full(len(curv), -1, np.int8)
    pos = curv >= 0
    out[pos] = np.searchsorted(thresholds[0], curv[pos], side='right')
    out[~pos & np.isfinite(curv)] = 7 + np.searchsorted(thresholds[1], -curv[~pos & np.isfinite(curv)], side='right')
    return out


def closest_on_triangles(p, a, b, c):
    """Vectorized Ericson closest point on triangle; all arrays (..., 3)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v, w = vb / den, vc / den
    res = a + ab * v[..., None] + ac * w[..., None]  # interior
    with np.errstate(divide='ignore', invalid='ignore'):
        # edge regions
        e_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        res = np.where(e_bc[..., None], b + (c - b) * t[..., None], res)
        e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        res = np.where(e_ac[..., None], a + ac * t[..., None], res)
        e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        res = np.where(e_ab[..., None], a + ab * t[..., None], res)
    # vertex regions
    res = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, res)
    res = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b, res)
    res = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, res)
    return res


class MeshDistance:
    """Point-to-mesh distance; candidates = faces incident to the k nearest vertices."""

    def __init__(self, vertices, faces, k=16):
        self.v, self.f, self.k = vertices, faces, k
        self.tree = cKDTree(vertices)
        order = np.argsort(faces.ravel(), kind='stable')
        vid = faces.ravel()[order]
        fid = (order // 3)
        counts = np.bincount(vid, minlength=len(vertices))
        width = counts.max()
        self.adj = np.full((len(vertices), width), -1, np.int64)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        pos = np.arange(len(vid)) - start[vid]
        self.adj[vid, pos] = fid

    def __call__(self, points, chunk=4000):
        out = np.full(len(points), np.nan)
        ok = np.isfinite(points).all(1)
        idx = np.flatnonzero(ok)
        for s in range(0, len(idx), chunk):
            ii = idx[s:s + chunk]
            p = points[ii]
            _, nv = self.tree.query(p, self.k)
            cand = self.adj[nv].reshape(len(ii), -1)
            valid = cand >= 0
            cand = np.where(valid, cand, 0)
            tri = self.v[self.f[cand]]  # (n, m, 3, 3)
            q = closest_on_triangles(p[:, None, :], tri[..., 0, :], tri[..., 1, :], tri[..., 2, :])
            d = np.linalg.norm(q - p[:, None, :], axis=-1)
            d[~valid] = np.inf
            out[ii] = d.min(1)
        return out


def sample(volume, inv_tkr, pts, order):
    flat = pts.reshape(-1, 3)
    ok = np.isfinite(flat).all(1)
    vox = flat[ok] @ inv_tkr[:3, :3].T + inv_tkr[:3, 3]
    out = np.full(len(flat), np.nan)
    out[ok] = map_coordinates(volume, vox.T, order=order, mode='nearest')
    return out.reshape(pts.shape[:-1])


def main(sid):
    m = M.loc[sid]
    fsdir = Path(m.freesurfer_subject_dir)
    reg = load_transform_matrix(m.transform_path)
    _, t_mov = load_dwi_geometry(m.md_image)
    affine = nib.load(m.md_image).affine
    inv_aff = np.linalg.inv(affine)
    to_t1 = np.linalg.inv(reg) @ t_mov  # DWI 1-based voxel -> T1 tkRAS

    ribbon_img = nib.load(fsdir / 'mri/ribbon.mgz')
    ribbon = np.asarray(ribbon_img.dataobj).astype(np.int16)
    aseg_img = nib.load(fsdir / 'mri/aseg.mgz')
    aseg = np.asarray(aseg_img.dataobj).astype(np.int32)
    assert np.allclose(ribbon_img.affine, aseg_img.affine) and ribbon.shape == aseg.shape
    inv_tkr = np.linalg.inv(ribbon_img.header.get_vox2ras_tkr())
    zooms = np.array(ribbon_img.header.get_zooms()[:3], float)
    gm = np.isin(ribbon, [3, 42]).astype(np.float64)
    csf = (np.isin(aseg, CSF_LABELS) | (aseg == 0)).astype(np.float64)
    blurred = {}
    for fwhm in FWHMS:
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2))) / zooms
        blurred[('gm', fwhm)] = gaussian_filter(gm, sigma, mode='nearest')
        blurred[('csf', fwhm)] = gaussian_filter(csf, sigma, mode='nearest')

    flagged = pd.read_csv(OUT / 'coordinate_volume_flagged_points_native.csv.gz')
    flagged = flagged[(flagged.subject_id == sid) & flagged.exceeds_gate]

    result, qc = {}, {'subject_id': sid}
    for hemi in ('lh', 'rh'):
        white, wf = fs.read_geometry(str(fsdir / 'surf' / f'{hemi}.white'))
        pial, pf = fs.read_geometry(str(fsdir / 'surf' / f'{hemi}.pial'))
        curv = fs.read_morph_data(str(fsdir / 'surf' / f'{hemi}.curv')).astype(float)
        cortex = cortex_mask(fsdir, hemi)
        assert len(curv) == len(white) == len(cortex)
        thr = bin_thresholds(curv[cortex])
        dist_pial, dist_white = MeshDistance(pial, pf), MeshDistance(white, wf)
        gm_label, wm_label = (3, 2) if hemi == 'lh' else (42, 41)
        other_gm = 42 if hemi == 'lh' else 3

        # ---- O2-FS native sampled coordinates
        ras = np.stack([np.stack([np.asarray(nib.load(COORD / sid / hemi / f'{a}_depth_{d:02d}.mgh').dataobj).reshape(-1)
                                  for a in 'xyz'], -1) for d in range(21)], 1).astype(np.float64)  # (n,21,3)
        assert ras.shape[0] == len(white)
        vox1 = ras @ inv_aff[:3, :3].T + inv_aff[:3, 3] + 1.0
        # mri_vol2surf writes 0 for samples outside the DWI field of view: such points are invalid, not (0,0,0).
        shape = np.array(nib.load(m.md_image).shape[:3])
        outside = (ras == 0).all(-1) | ((vox1 - 1 < 0) | (vox1 - 1 > shape - 1)).any(-1)
        vox1[outside] = np.nan
        qc[f'{hemi}_o2fs_outside_fov_points_cortex'] = int(outside[cortex].sum())
        qc[f'{hemi}_o2fs_outside_fov_vertices_cortex'] = int(outside[cortex].any(1).sum())
        o2 = vox1 @ to_t1[:3, :3].T + to_t1[:3, 3]
        back = transform_points_to_dwi(np.nan_to_num(o2.reshape(-1, 3)), reg, t_mov) - 1
        roundtrip = float(np.nanmax(np.abs(back - (vox1.reshape(-1, 3) - 1))[np.isfinite(vox1.reshape(-1, 3)).all(1)]))
        assert roundtrip < 1e-6, roundtrip
        white_check = np.linalg.norm(o2[:, 20] - white, axis=1)[cortex]
        white_check = white_check[np.isfinite(white_check)]
        qc[f'{hemi}_o2fs_projfrac0_to_white_vertex_mm_median'] = float(np.median(white_check))
        qc[f'{hemi}_o2fs_projfrac0_to_white_vertex_mm_p999'] = float(np.quantile(white_check, .999))
        qc[f'{hemi}_t1_dwi_roundtrip_max_vox'] = roundtrip
        flag = np.zeros((len(white), 21), bool)
        fh = flagged[flagged.hemisphere == hemi]
        flag[fh.vertex_id.values, fh.depth_index.values] = True
        o2 = o2[cortex]
        sets = {'O2-FS': dict(points=o2, curv=curv[cortex], flag=flag[cortex])}

        # ---- O3 actual column points, all valid fsaverage columns
        z = np.load(m[f'column_{hemi}'])
        valid = z['column_valid'].astype(bool)
        pts = z['column_points'][valid].astype(np.float64)
        endpoint_dev = max(float(np.max(np.abs(pts[:, 0] - z['pial_endpoint'][valid]))),
                           float(np.max(np.abs(pts[:, -1] - z['white_endpoint'][valid]))))
        assert endpoint_dev < 1e-6, endpoint_dev
        qc[f'{hemi}_o3_endpoint_vs_stored_max_mm'] = endpoint_dev
        ocurv = np.einsum('ij,ij->i', z['barycentric_weights'][valid], curv[z['source_vertex_ids'][valid]])
        sets['O3'] = dict(points=pts, curv=ocurv, flag=np.zeros(pts.shape[:2], bool))

        for method, s in sets.items():
            p = s['points']
            rib = sample(ribbon.astype(np.float64), inv_tkr, p, 0).round()
            cls = np.full(rib.shape, 3, np.int8)
            cls[rib == gm_label] = 0
            cls[rib == other_gm] = 1
            cls[np.isin(rib, [2, 41])] = 2
            cls[~np.isfinite(p).all(-1)] = -1
            entry = dict(curvature_bin=assign_bins(s['curv'], thr), curvature=s['curv'],
                         pial_distance_mm=dist_pial(p[:, 0]), white_distance_mm=dist_white(p[:, 20]),
                         ribbon_class=cls, flagged=s['flag'])
            for (tissue, fwhm), vol in blurred.items():
                entry[f'{tissue}_{fwhm}'] = sample(vol, inv_tkr, p, 1).astype(np.float32)
            result[(method, hemi)] = entry
            qc[f'{hemi}_{method}_n_points'] = int(len(p))
            print(sid, hemi, method, len(p), flush=True)

    save = {f'{meth}__{hemi}__{k}': v for (meth, hemi), e in result.items() for k, v in e.items()}
    (OUT / 'geometry_points').mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'geometry_points' / f'{sid}.npz', **save)
    (OUT / 'geometry_points' / f'{sid}.qc.json').write_text(json.dumps(qc, indent=2) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', required=True)
    main(ap.parse_args().subject)
