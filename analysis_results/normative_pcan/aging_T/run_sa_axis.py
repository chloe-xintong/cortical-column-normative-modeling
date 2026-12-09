"""S-A axis / thickness-slope comparison (post hoc). Record: SA_AXIS_COMPARISON_2026-12-06.md.
Run from repo root: python analysis_results/normative_pcan/aging_T/run_sa_axis.py
Output: sa_axis/{node_maps,dk_maps,correlations}.csv, run_metadata.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'analysis_results/figure6_modeling/v2sim'))
from analysis_results.figure6_modeling import v4z  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a9 import corr, FS, SEED, N_SPINS  # noqa: E402
from common import nodes  # noqa: E402

OUT = HERE / 'sa_axis'
SRC = OUT / 'source'   # neuromaps sydnor2021 SAaxis + neuromaps fsLR-32k atlas spheres (osf 4mw3a)
MD5 = {'L': 'b15cca875e26a4d5281e4c0f7de698e7', 'R': '5a01ee61055ac887b2d8b1075d64fc2c'}


def sa_axis_at(hemis, vertex):
    """Nearest fsLR-32k vertex (on the fsLR sphere deformed to fsaverage) for each fsaverage vertex."""
    out = np.full(len(vertex), np.nan)
    for hemi, H in (('lh', 'L'), ('rh', 'R')):
        f = SRC / f'source-sydnor2021_desc-SAaxis_space-fsLR_den-32k_hemi-{H}_feature.func.gii'
        assert hashlib.md5(f.read_bytes()).hexdigest() == MD5[H]
        val = nib.load(f).agg_data().astype(float)
        sph = nib.load(SRC / f'tpl-fsLR_space-fsaverage_den-32k_hemi-{H}_sphere.surf.gii').agg_data('pointset')
        fsa, _ = fsio.read_geometry(str(FS / f'{hemi}.sphere'))
        ix = np.flatnonzero(hemis == hemi)
        u = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
        d, j = cKDTree(u(sph)).query(u(fsa[vertex[ix]]))
        v = val[j]
        v[v == 0] = np.nan          # medial wall is 0 in the source map
        out[ix] = v
    return out


def thickness_slope(c):
    """Per-node OLS slope of thickness on age/10 + sex (mm per decade), complete cases per node."""
    T = c['thick']
    X = np.c_[np.ones(len(T)), c['age'] / 10, (c['sex'] == 2).astype(float)]
    b = np.full(T.shape[1], np.nan)
    for k in range(T.shape[1]):
        ok = np.isfinite(T[:, k])
        b[k] = np.linalg.lstsq(X[ok], T[ok, k], rcond=None)[0][1]
    return b


def thickness_delta(c):
    """Per-node thickness change 55->75 y (mm): OLS on A8's natural spline of age (v4z knots, all CN) + sex."""
    T = c['thick']
    knots = v4z.spline_knots(c['age'])
    X = np.c_[np.ones(len(T)), v4z.natural_spline(c['age'], knots), (c['sex'] == 2).astype(float)]
    g = (v4z.natural_spline(np.array([75.]), knots) - v4z.natural_spline(np.array([55.]), knots))[0]
    out = np.full(T.shape[1], np.nan)
    for k in range(T.shape[1]):
        ok = np.isfinite(T[:, k])
        out[k] = g @ np.linalg.lstsq(X[ok], T[ok, k], rcond=None)[0][1:3]
    return out


def main():
    OUT.mkdir(exist_ok=True)
    pos = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/task6/t_layer/positions.csv')
    meta = pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    assert len(meta) == 4687 and np.array_equal(meta.node_position, np.arange(4687))
    hemis = meta.hemisphere.to_numpy(str)
    vertex = meta.fsaverage_vertex_id.to_numpy(int)
    labels = (meta.hemisphere + '_' + meta.dk_label_name).to_numpy(str)
    nd = nodes()
    assert np.array_equal(nd.fsaverage_vertex_id.to_numpy(int), vertex)
    keep = nd.in_mask.to_numpy(bool)

    coords = np.empty((4687, 3))
    for hemi in ('lh', 'rh'):
        ix = np.flatnonzero(hemis == hemi)
        coords[ix] = fsio.read_geometry(str(FS / f'{hemi}.sphere'))[0][vertex[ix]]
    coords /= np.linalg.norm(coords, axis=1, keepdims=True)

    c = v4z.cohort(False)
    a8 = pd.read_csv(HERE / 'a8_node_delta_point.csv')
    r9 = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/r9_node_strata/node_slopes.csv')
    assert len(r9) == keep.sum()
    r9A = np.full(4687, np.nan); r9A[keep] = r9.slope_A.to_numpy()

    refs = {'SA_axis': sa_axis_at(hemis, vertex), 'thickness_delta_55_75': thickness_delta(c),
            'thickness_slope': thickness_slope(c)}   # last = full-age linear, sensitivity
    outs = {f'A8_PC{i}': a8[f'PC{i}_delta_T_equivalent'].to_numpy(float) for i in (1, 2, 3)}
    outs['R9_A'] = r9A
    node = pd.DataFrame({'node_position': np.arange(4687), 'hemisphere': hemis, 'dk': labels,
                         'fsaverage_vertex_id': vertex, 'in_r9_mask': keep, **refs, **outs})
    node.to_csv(OUT / 'node_maps.csv', index=False)

    regions = np.unique(labels)
    assert len(regions) == 68
    rid = np.searchsorted(regions, labels)
    dk = node.groupby('dk')[list(refs) + list(outs)].mean().loc[regions]
    cen = np.stack([coords[rid == r].mean(0) for r in range(68)])
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    rhemi = np.array([r.split('_')[0] for r in regions])
    dk.to_csv(OUT / 'dk_maps.csv')

    # One rotation per iteration (same draw sequence as run_a9.spin_maps), applied at both levels.
    rng = np.random.default_rng(SEED)
    mirror = np.diag([-1., 1., 1.])
    spins = {'node': [], 'dk': []}
    for _ in range(N_SPINS):
        R = Rotation.random(random_state=rng).as_matrix()
        for lvl, xyz, hh in (('node', coords, hemis), ('dk', cen, rhemi)):
            idx = np.empty(len(hh), int)
            for hemi, M in (('lh', R), ('rh', mirror @ R @ mirror)):
                ix = np.flatnonzero(hh == hemi)
                idx[ix] = ix[cKDTree(xyz[ix]).query(xyz[ix] @ M)[1]]
            spins[lvl].append(idx)

    rows = []
    for lvl, tab in (('node', node), ('dk', dk)):
        for rname in refs:
            x = tab[rname].to_numpy(float)
            for oname in outs:
                y = tab[oname].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                obs = corr(x[ok], y[ok])
                null = []
                for idx in spins[lvl]:
                    xs = x[idx]; m = np.isfinite(xs) & np.isfinite(y)
                    null.append(corr(xs[m], y[m]))
                null = np.asarray(null)
                rows.append(dict(level=lvl, reference=rname, outcome=oname, n=int(ok.sum()), rho=obs,
                                 spin_p=(1 + np.sum(np.abs(null) >= abs(obs))) / (N_SPINS + 1),
                                 null_2p5=np.percentile(null, 2.5), null_97p5=np.percentile(null, 97.5),
                                 role=('sensitivity (full-age linear thickness)' if rname == 'thickness_slope' else
                                       'primary' if oname in ('A8_PC1', 'R9_A') else 'reference (partial-volume affected)')))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'correlations.csv', index=False)
    (OUT / 'run_metadata.json').write_text(json.dumps({
        'record': 'SA_AXIS_COMPARISON_2026-12-06.md', 'spin_seed': SEED, 'n_spins': N_SPINS,
        'n_subjects_thickness': int(len(c['ids'])), 'sa_axis_nan_nodes': int(np.isnan(refs['SA_axis']).sum()),
        'a8_units': 'PC*_delta_T_equivalent (as A9 / TableS_A8_DK68)',
        'sa_source': 'neuromaps sydnor2021 SAaxis fsLR-32k; nearest vertex via tpl-fsLR_space-fsaverage sphere'}, indent=1))
    print(res.to_string(index=False))


if __name__ == '__main__':
    main()
