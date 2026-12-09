"""Supplementary illustration: one insula top-20 O2-FS pial-endpoint outlier on a coronal T1 slice.

White and pial contours are plane-triangle intersections. O2-FS path: actual native
mri_vol2surf coordinate-volume samples (21 depths) for that vertex, in T1 tkRAS.
O3 path: the valid fsaverage column whose white endpoint is closest to this native white vertex.
Slice: the near-coronal oblique plane through the white vertex that contains the O2-FS
projection direction (normal = anterior axis made orthogonal to that direction), so the
O2-FS path lies in the plane; the O3 path is projected and its out-of-plane offset printed.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).parent))
from geometry_metrics import M, OUT, COORD, load_transform_matrix, load_dwi_geometry  # noqa: E402
import pandas as pd  # noqa: E402

top = pd.read_csv(OUT / 'pial_endpoint_top20_o2fs.csv')
row = top[(top.aparc_label == 'insula') & (top.white_valence >= 5)].iloc[0]  # skip the single valence-3 spike vertex
sid, hemi, v = row.subject_id, row.hemisphere, int(row.native_vertex)
m = M.loc[sid]
fsdir = Path(m.freesurfer_subject_dir)
white, wf = fs.read_geometry(str(fsdir / 'surf' / f'{hemi}.white'))
pial, pf = fs.read_geometry(str(fsdir / 'surf' / f'{hemi}.pial'))

# O2-FS actual sampled path (scanner RAS -> T1 tkRAS, as geometry_metrics.py)
reg = load_transform_matrix(m.transform_path)
_, t_mov = load_dwi_geometry(m.md_image)
inv_aff = np.linalg.inv(nib.load(m.md_image).affine)
to_t1 = np.linalg.inv(reg) @ t_mov
ras = np.array([[np.asarray(nib.load(COORD / sid / hemi / f'{a}_depth_{d:02d}.mgh').dataobj).reshape(-1)[v] for a in 'xyz'] for d in range(21)], float)
o2 = (ras @ inv_aff[:3, :3].T + inv_aff[:3, 3] + 1) @ to_t1[:3, :3].T + to_t1[:3, 3]

# O3 column with the largest barycentric weight on this vertex
z = np.load(m[f'column_{hemi}'])
dw = np.linalg.norm(z['white_endpoint'] - white[v], axis=1)
dw[~z['column_valid'].astype(bool)] = np.inf
col = int(np.argmin(dw))
o3 = z['column_points'][col]

c0 = white[v]
u_proj = (o2[0] - o2[-1]) / np.linalg.norm(o2[0] - o2[-1])
t1 = nib.load(fsdir / 'mri/nu.mgz')
vol = np.asarray(t1.dataobj, float)
inv_tkr = np.linalg.inv(t1.header.get_vox2ras_tkr())
from matplotlib.collections import LineCollection  # noqa: E402


def panel(ax, n, e1, e2, title, xlabel, ylabel, half=14.0, res=0.1):
    g = np.arange(-half, half, res)
    X, Z = np.meshgrid(g, g)
    P = c0 + X[..., None] * e1 + Z[..., None] * e2
    img = map_coordinates(vol, (P.reshape(-1, 3) @ inv_tkr[:3, :3].T + inv_tkr[:3, 3]).T, order=1).reshape(X.shape)
    to2d = lambda p: ((np.atleast_2d(p) - c0) @ e1, (np.atleast_2d(p) - c0) @ e2)

    def contour(verts, faces):
        sd = (verts - c0) @ n
        sv = sd[faces]
        tri = verts[faces]
        cross = (sv.min(1) < 0) & (sv.max(1) >= 0)
        segs = []
        for t, q in zip(tri[cross], sv[cross]):
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if (q[a] >= 0) != (q[b] >= 0):
                    f = q[a] / (q[a] - q[b])
                    pts.append(t[a] + f * (t[b] - t[a]))
            if len(pts) == 2:
                (x1, x2), (y1, y2) = to2d(np.array(pts))
                segs.append([(x1, y1), (x2, y2)])
        return segs

    ax.imshow(img, cmap='gray', origin='lower', extent=(g[0], g[-1], g[0], g[-1]))
    ax.add_collection(LineCollection(contour(white, wf), colors='#3b82f6', lw=1.2, label='white surface'))
    ax.add_collection(LineCollection(contour(pial, pf), colors='#ef4444', lw=1.2, label='pial surface'))
    ax.plot(*to2d(o2), '-o', color='#facc15', ms=2.5, lw=1.5, label='O2-FS normal projection (white→pial end)')
    ax.plot(*to2d(o3), '-o', color='#22c55e', ms=2.5, lw=1.5, label='O3 column (pial↔white)')
    ax.plot(*to2d(white[v]), 's', color='#3b82f6', mec='k', ms=7, label='white vertex')
    ax.plot(*to2d(pial[v]), 's', color='#ef4444', mec='k', ms=7, label='matching pial vertex')
    ax.plot(*to2d(o2[0]), '*', color='#facc15', mec='k', ms=13, label='O2-FS pial-end sample')
    ax.set_xlim(g[0], g[-1]); ax.set_ylim(g[0], g[-1])
    ax.set_xlabel(xlabel, fontsize=8); ax.set_ylabel(ylabel, fontsize=8); ax.set_title(title, fontsize=8.5)
    return dict(o2fs_max_out_of_plane_mm=float(np.abs((o2 - c0) @ n).max()), o3_max_out_of_plane_mm=float(np.abs((o3 - c0) @ n).max()),
                pial_vertex_out_of_plane_mm=float(abs((pial[v] - c0) @ n)))


fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.0))
cor = panel(axes[0], np.array([0., 1., 0.]), np.array([1., 0., 0.]), np.array([0., 0., 1.]),
            'a  Coronal slice through the white vertex', 'x (R, mm)', 'z (S, mm)')
n_ob = np.array([0., 1., 0.]) - u_proj[1] * u_proj; n_ob /= np.linalg.norm(n_ob)
obl = panel(axes[1], n_ob, np.cross(n_ob, u_proj), u_proj,
            f'b  Oblique slice containing the O2-FS projection (tilt {np.degrees(np.arccos(abs(n_ob[1]))):.0f}° from coronal)',
            'in-plane mm', 'mm along O2-FS projection')
axes[0].legend(loc='lower left', fontsize=6.5, framealpha=.85)
fig.suptitle(f'{sid} {hemi} insula, native vertex {v}: O2-FS pial-end error {row.distance_mm:.2f} mm '
             f'(normal vs white→pial angle {row.normal_vs_white_to_pial_angle_deg:.0f}°). Paths are orthogonal projections onto each slice.', fontsize=8.5)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'FigS_insula_projection_example.{ext}', dpi=300)
print(sid, hemi, v, 'coronal', cor, 'oblique', obl, 'O3 column', col, 'white end to vertex', float(dw[col]))
