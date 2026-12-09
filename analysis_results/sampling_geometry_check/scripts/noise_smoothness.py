"""Step 6: extra smoothness from O2-FS template mapping, measured with white noise.

Per subject: one fixed-seed standard-normal volume on the MD voxel grid
(seed = default_rng([20261206, subject number])). At depth 0.5:
  O2-FS: complete workflow, mri_vol2surf --trgsubject fsaverage --projfrac 0.5 --interp trilinear.
  O3:    complete workflow, trilinear sampling of the stored column point at depth 0.5
         (same transform, bounds rule and map_coordinates settings as sample_template_columns.py).
At the retained ico4 nodes (4,687) both methods' values are compared by within-subject
Pearson correlation of node pairs, binned by geodesic distance on fsaverage white.

Usage:
  python noise_smoothness.py --prepare D0086   # noise + O2-FS mri_vol2surf (SLURM array)
  python noise_smoothness.py --summarize
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).parent))
from geometry_metrics import M, OUT, ROOT, load_transform_matrix, load_dwi_geometry, transform_points_to_dwi  # noqa: E402
sys.path.insert(0, str(ROOT / 'analysis_results/figure4/scripts'))
from build_geodesic_pair_tables import build_graph  # noqa: E402

NOISE = OUT / 'noise'
SUBJECTS = list(pd.read_csv(OUT / 'subjects_20.csv').subject_id)
ICO4 = Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs/template/ico4_vertex_order.csv')
FSAVG = Path('/home/apps/freesurfer/subjects/fsaverage')
DEPTH_INDEX = 10  # depth 0.5
BINS = np.arange(0, 42, 2.0)  # geodesic distance bins (mm)


def prepare(sid):
    m = M.loc[sid]
    folder = NOISE / sid
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'noise.nii.gz'
    if not path.is_file():
        ref = nib.load(m.md_image)
        rng = np.random.default_rng([20261206, int(sid[1:])])
        data = rng.standard_normal(ref.shape[:3]).astype(np.float32)
        nib.save(nib.Nifti1Image(data, ref.affine, ref.header), path)
    env = os.environ.copy()
    env['FREESURFER_HOME'] = '/home/apps/freesurfer'
    env['SUBJECTS_DIR'] = '/mnt/newStor/paros/paros_WORK/xintong/data/processed/t1_freesurfer'
    for hemi in ('lh', 'rh'):
        target = folder / f'o2fs_{hemi}_depth_10.mgh'
        if target.is_file() and target.stat().st_size > 0:
            continue
        command = ['/home/apps/freesurfer/bin/mri_vol2surf', '--mov', str(path), '--reg', str(m.transform_path),
                   '--srcsubject', sid, '--hemi', hemi, '--trgsubject', 'fsaverage',
                   '--projfrac', '0.50', '--interp', 'trilinear', '--o', str(target)]
        with (folder / f'o2fs_{hemi}.log').open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert target.stat().st_size > 0


def o3_values(sid, hemi, noise):
    m = M.loc[sid]
    z = np.load(m[f'column_{hemi}'])
    reg = load_transform_matrix(m.transform_path)
    _, t_mov = load_dwi_geometry(m.md_image)
    pts = transform_points_to_dwi(z['column_points'][:, DEPTH_INDEX], reg, t_mov) - 1.0
    ok = z['mapping_valid'].astype(bool) & np.all((pts >= 0) & (pts <= np.array(noise.shape) - 1), axis=1)
    out = np.full(len(pts), np.nan)
    out[ok] = map_coordinates(noise, pts[ok].T, order=1, mode='nearest')
    return out


def geodesic_pairs(hemi, nodes):
    v, f = fs.read_geometry(str(FSAVG / 'surf' / f'{hemi}.white'))
    graph = build_graph(v, f)
    dist = dijkstra(graph, indices=nodes, limit=BINS[-1])[:, nodes]
    i, j = np.triu_indices(len(nodes), 1)
    d = dist[i, j]
    keep = np.isfinite(d)
    nn = np.where(np.eye(len(nodes), dtype=bool), np.inf, dist).argmin(1)
    return i[keep], j[keep], d[keep], nn, dist[np.arange(len(nodes)), nn]


def summarize():
    ico = pd.read_csv(ICO4)
    ico = ico[ico.in_analysis_mask.astype(bool)]
    rows, nn_rows = [], []
    for hemi in ('lh', 'rh'):
        nodes = ico[ico.hemisphere == hemi].sort_values('ico_node_id').fsaverage_vertex_id.to_numpy()
        i, j, d, nn, nnd = geodesic_pairs(hemi, nodes)
        b = np.digitize(d, BINS) - 1
        for sid in SUBJECTS:
            noise = np.asarray(nib.load(NOISE / sid / 'noise.nii.gz').dataobj, dtype=np.float64)
            vals = {'O2-FS': np.asarray(nib.load(NOISE / sid / f'o2fs_{hemi}_depth_10.mgh').dataobj).reshape(-1)[nodes].astype(float),
                    'O3': o3_values(sid, hemi, noise)[nodes]}
            for method, x in vals.items():
                ok = np.isfinite(x)
                good = ok[i] & ok[j]
                for k in range(len(BINS) - 1):
                    sel = good & (b == k)
                    r = np.corrcoef(x[i[sel]], x[j[sel]])[0, 1] if sel.sum() > 10 else np.nan
                    rows.append(dict(subject_id=sid, hemisphere=hemi, method=method, bin_lo_mm=BINS[k], bin_hi_mm=BINS[k + 1],
                                     n_pairs=int(sel.sum()), r=r))
                okn = ok & ok[nn]
                nn_rows.append(dict(subject_id=sid, hemisphere=hemi, method=method, n_nodes=int(okn.sum()),
                                    nn_distance_median_mm=float(np.median(nnd[okn])),
                                    r_nearest_neighbor=float(np.corrcoef(x[okn], x[nn[okn]])[0, 1]),
                                    node_sd=float(np.nanstd(x)), n_nan_nodes=int((~ok).sum())))
            print(sid, hemi, flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / 'noise_smoothness_by_subject.csv', index=False)
    nnt = pd.DataFrame(nn_rows)
    nnt.to_csv(OUT / 'noise_nearest_neighbor_by_subject.csv', index=False)
    # Subject-level summary: per subject, average the two hemispheres, then mean/min/max over 20 subjects.
    s = per.groupby(['method', 'bin_lo_mm', 'bin_hi_mm', 'subject_id']).r.mean().groupby(['method', 'bin_lo_mm', 'bin_hi_mm'])
    summary = s.agg(r_mean='mean', r_sd='std', r_min='min', r_max='max').reset_index()
    summary['n_pairs_total'] = per.groupby(['method', 'bin_lo_mm', 'bin_hi_mm']).n_pairs.sum().values
    summary.to_csv(OUT / 'noise_smoothness.csv', index=False)
    n = nnt.groupby(['method', 'subject_id']).r_nearest_neighbor.mean().groupby('method').agg(['mean', 'std', 'min', 'max'])
    print(summary.pivot(index='bin_lo_mm', columns='method', values='r_mean').round(3).head(10))
    print(n.round(3))
    print(nnt.groupby('method')[['nn_distance_median_mm', 'node_sd', 'n_nan_nodes']].mean())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare')
    g.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    prepare(a.prepare) if a.prepare else summarize()
