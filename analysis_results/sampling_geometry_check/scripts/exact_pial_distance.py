"""Exact pial-endpoint distances for every point whose k=16-neighbour approximation is nonzero.

Exact search: a triangle with centroid c and centroid-to-vertex radius r_t can only
lie within distance d of p if |p - c| - r_t <= d. All triangles whose centroid lies
within d + max(r_t) of p are tested (complete; no triangle can be missed), where d
is the approximate distance (an upper bound on the true distance).
O3 points with exact distance > 1e-6 mm are additionally checked by literal brute force over all triangles.
Writes geometry_points/<sid>_pial_exact.npz with corrected distances, closest
triangle id and closest point.
"""
import argparse
from pathlib import Path
import sys

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from geometry_metrics import M, OUT, COORD, cortex_mask, closest_on_triangles, load_transform_matrix, load_dwi_geometry  # noqa: E402


def o2fs_pial_points(sid, hemi, cortex):
    m = M.loc[sid]
    reg = load_transform_matrix(m.transform_path)
    _, t_mov = load_dwi_geometry(m.md_image)
    img = nib.load(m.md_image)
    inv_aff = np.linalg.inv(img.affine)
    to_t1 = np.linalg.inv(reg) @ t_mov
    ras = np.stack([np.asarray(nib.load(COORD / sid / hemi / f'{a}_depth_00.mgh').dataobj).reshape(-1) for a in 'xyz'], -1).astype(float)
    vox1 = ras @ inv_aff[:3, :3].T + inv_aff[:3, 3] + 1.0
    shape = np.array(img.shape[:3])
    outside = (ras == 0).all(-1) | ((vox1 - 1 < 0) | (vox1 - 1 > shape - 1)).any(-1)
    vox1[outside] = np.nan
    return (vox1 @ to_t1[:3, :3].T + to_t1[:3, 3])[cortex]


def exact(points, upper, v, f, chunk=2000):
    tri = v[f]
    cen = tri.mean(1)
    rad = np.linalg.norm(tri - cen[:, None], axis=-1).max(1)
    rmax = rad.max()
    tree = cKDTree(cen)
    dist = np.full(len(points), np.nan)
    face = np.full(len(points), -1)
    closest = np.full((len(points), 3), np.nan)
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk]
        lists = tree.query_ball_point(p, upper[s:s + chunk] + rmax + 1e-9)
        lens = np.array([len(x) for x in lists])
        pid = np.repeat(np.arange(len(p)), lens)
        fid = np.concatenate([np.asarray(x, int) for x in lists]) if lens.sum() else np.zeros(0, int)
        q = closest_on_triangles(p[pid], tri[fid, 0], tri[fid, 1], tri[fid, 2])
        d = np.linalg.norm(q - p[pid], axis=1)
        order = np.lexsort((d, pid))
        first = order[np.r_[0, np.flatnonzero(np.diff(pid[order])) + 1]] if len(order) else order
        dist[s + pid[first]] = d[first]
        face[s + pid[first]] = fid[first]
        closest[s + pid[first]] = q[first]
    return dist, face, closest


def brute(p, v, f):
    tri = v[f]
    q = closest_on_triangles(p[None], tri[:, 0], tri[:, 1], tri[:, 2])
    d = np.linalg.norm(q - p, axis=1)
    i = int(np.argmin(d))
    return d[i], i, q[i]


def main(sid):
    m = M.loc[sid]
    fsdir = Path(m.freesurfer_subject_dir)
    old = np.load(OUT / 'geometry_points' / f'{sid}.npz')
    save = {}
    for hemi in ('lh', 'rh'):
        pial, pf = fs.read_geometry(str(fsdir / 'surf' / f'{hemi}.pial'))
        cortex = cortex_mask(fsdir, hemi)
        z = np.load(m[f'column_{hemi}'])
        valid = z['column_valid'].astype(bool)
        pts = {'O2-FS': o2fs_pial_points(sid, hemi, cortex), 'O3': z['column_points'][valid, 0].astype(float)}
        for method, p in pts.items():
            approx = old[f'{method}__{hemi}__pial_distance_mm']
            assert len(approx) == len(p)
            sel = np.flatnonzero(np.isfinite(approx) & (approx > 1e-9))  # all nonzero approximations recomputed exactly
            d, fid, q = exact(p[sel], approx[sel], pial, pf)
            if method == 'O3':
                for j, i in [(j, sel[j]) for j in np.flatnonzero(d > 1e-6)]:  # brute-force any nonzero O3
                    bd, bf, bq = brute(p[i], pial, pf)
                    assert abs(bd - d[j]) < 1e-9, (sid, hemi, i, bd, d[j])
            corrected = approx.copy()
            corrected[sel] = d
            save[f'{method}__{hemi}__pial_distance_exact_mm'] = corrected
            save[f'{method}__{hemi}__recomputed_index'] = sel
            save[f'{method}__{hemi}__closest_face'] = fid
            save[f'{method}__{hemi}__closest_point'] = q
            save[f'{method}__{hemi}__point'] = p[sel]
            print(sid, hemi, method, len(sel), 'changed', int((np.abs(d - approx[sel]) > 1e-9).sum()), flush=True)
    np.savez_compressed(OUT / 'geometry_points' / f'{sid}_pial_exact.npz', **save)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', required=True)
    main(ap.parse_args().subject)
