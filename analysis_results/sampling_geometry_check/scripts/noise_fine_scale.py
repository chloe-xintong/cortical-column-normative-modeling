"""Supplementary to step 6 (beyond PLAN): noise correlation between adjacent full-resolution fsaverage vertices
(retained cortex), and node-value SD, for O2-FS (complete workflow) and O3. Same noise volumes."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib, nibabel.freesurfer.io as fs
sys.path.insert(0, str(Path(__file__).parent))
from noise_smoothness import NOISE, SUBJECTS, FSAVG, o3_values, OUT
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'figure4/scripts'))
from build_geodesic_pair_tables import valid_template_mask
rows = []
for hemi in ('lh', 'rh'):
    v, f = fs.read_geometry(str(FSAVG / 'surf' / f'{hemi}.white'))
    mask = valid_template_mask(FSAVG, hemi)[0]
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    e = e[mask[e[:, 0]] & mask[e[:, 1]]]
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    for sid in SUBJECTS:
        noise = np.asarray(nib.load(NOISE / sid / 'noise.nii.gz').dataobj, dtype=np.float64)
        vals = {'O2-FS': np.asarray(nib.load(NOISE / sid / f'o2fs_{hemi}_depth_10.mgh').dataobj).reshape(-1).astype(float),
                'O3': o3_values(sid, hemi, noise)}
        for meth, x in vals.items():
            ok = np.isfinite(x[e[:, 0]]) & np.isfinite(x[e[:, 1]])
            rows.append(dict(subject_id=sid, hemisphere=hemi, method=meth, n_edges=int(ok.sum()),
                             edge_length_median_mm=float(np.median(length[ok])),
                             r_adjacent_vertices=float(np.corrcoef(x[e[ok, 0]], x[e[ok, 1]])[0, 1]),
                             vertex_sd=float(np.nanstd(x[mask]))))
t = pd.DataFrame(rows)
t.to_csv(OUT / 'noise_adjacent_vertex_by_subject.csv', index=False)
s = t.groupby(['method', 'subject_id'])[['r_adjacent_vertices', 'vertex_sd', 'edge_length_median_mm']].mean()
print(s.groupby('method').agg(['mean', 'min', 'max']).round(3).T)
w = s.r_adjacent_vertices.unstack(0); print('O2-FS > O3 in', int((w['O2-FS'] > w['O3']).sum()), 'of 20; mean diff', round(float((w['O2-FS'] - w['O3']).mean()), 3))
