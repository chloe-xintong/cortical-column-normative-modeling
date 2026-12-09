"""A10 Step 2: young-CN baseline maps, subject bootstrap and spatial spins."""
from pathlib import Path
import json
import sys

import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.figure6_modeling import v4z  # noqa: E402

FIG3 = Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure3_depth_thickness_coverage95/tables/figure3B_pca_loadings.csv')
FS = Path('/home/apps/freesurfer/subjects/fsaverage/surf')
N_BOOT, N_SPIN = 2000, 1000
OUTCOMES = ('depth_contrast', 'fig3_gradient', 'fig3_boundaries_middle')
SPIN_CACHE = {}


def mean_maps(subject_values, regions):
    """Maps in A8 node order and 68-region lexical order."""
    node = np.nanmean(subject_values, axis=0)
    dk = np.stack([np.nanmean(node[regions == r], axis=0) for r in np.unique(regions)])
    return node, dk


def sphere_coords(atlas, regions):
    xyz = np.empty((len(atlas), 3))
    for hemi in ('lh', 'rh'):
        ix = np.flatnonzero(atlas.hemisphere.eq(hemi))
        sphere, _ = fs.read_geometry(str(FS / f'{hemi}.sphere'))
        xyz[ix] = sphere[atlas.fsaverage_vertex_id.to_numpy(int)[ix]]
    xyz /= np.linalg.norm(xyz, axis=1)[:, None]
    names = np.unique(regions)
    rid = np.searchsorted(names, regions)
    cen = np.stack([xyz[rid == i].mean(axis=0) for i in range(len(names))])
    cen /= np.linalg.norm(cen, axis=1)[:, None]
    return xyz, cen


def spins(coords, hemis, valid, rotations):
    ix = np.flatnonzero(valid)
    pts = coords[ix]
    hh = hemis[ix]
    mirror = np.diag([-1., 1., 1.])
    result = []
    for R in rotations:
        out = np.empty(len(ix), int)
        for hemi, M in [('lh', R), ('rh', mirror @ R @ mirror)]:
            sub = np.flatnonzero(hh == hemi)
            assert len(sub) > 0
            out[sub] = sub[cKDTree(pts[sub]).query(pts[sub] @ M)[1]]
        result.append(out)
    return result


def omnibus(y, labels):
    unique, inv = np.unique(labels, return_inverse=True)
    assert len(unique) >= 2
    counts = np.bincount(inv)
    means = np.bincount(inv, weights=y) / counts
    return float(np.sum(counts * (means - np.mean(y)) ** 2) / (len(unique) - 1))


def residual_rank(x, controls):
    X = np.column_stack([np.ones(len(x)), *[rankdata(z) for z in controls.T]])
    return rankdata(x) - X @ np.linalg.lstsq(X, rankdata(x), rcond=None)[0]


def test(y, x, controls, spec, coords, hemis, rotations):
    valid = np.isfinite(y) & np.isfinite(controls).all(axis=1)
    if spec.startswith('iv_'):
        valid &= np.isfinite(x)
    else:
        valid &= pd.notna(x)
        valid &= (x != 'mixed')
    yy, xx, cc = y[valid], x[valid], controls[valid]
    assert len(yy) > 25
    key = (len(coords), valid.tobytes())
    if key not in SPIN_CACHE:
        SPIN_CACHE[key] = spins(coords, hemis, valid, rotations)
    spun = SPIN_CACHE[key]
    if spec.endswith('_omnibus'):
        obs = omnibus(yy, xx)
        null = np.array([omnibus(yy, xx[ix]) for ix in spun])
        center = np.median(null)
        p = (1 + np.sum(np.abs(null - center) >= abs(obs - center))) / (len(null) + 1)
        metric = 'between_class_mean_square'
    elif spec == 'iv_spearman':
        obs = float(spearmanr(xx, yy).statistic)
        null = np.array([spearmanr(xx[ix], yy).statistic for ix in spun])
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (len(null) + 1)
        metric = 'spearman_rho'
    elif spec == 'iv_partial':
        xr, yr = residual_rank(xx, cc), residual_rank(yy, cc)
        obs = float(np.corrcoef(xr, yr)[0, 1])
        null = np.array([np.corrcoef(xr[ix], yr)[0, 1] for ix in spun])
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (len(null) + 1)
        metric = 'partial_spearman_rho'
    else:
        raise ValueError(spec)
    return {'estimate': obs, 'metric': metric, 'spin_p': p, 'n_spatial_units': int(valid.sum()),
            'n_unique_spins': len({tuple(ix) for ix in spun}),
            'null_median': float(np.median(null))}


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    assert len(atlas) == 4687 and len(dk_atlas) == 68
    cohort = v4z.cohort(False)
    young = np.flatnonzero(~cohort['older'])
    assert len(young) == 37 and len(cohort['ids']) == 193
    profile = cohort['y'][young].astype(float)
    assert profile.shape == (37, 4687, 21)
    profile[~np.isfinite(profile).all(axis=2)] = np.nan
    load = pd.read_csv(FIG3)
    assert len(load) == 21 and np.allclose(load.normalized_depth, np.arange(21) / 20)
    centered = profile - np.nanmean(profile, axis=2, keepdims=True)
    shape = centered - load.pca_feature_mean.to_numpy()[None, None, :]
    per_subject = np.stack([
        (np.nanmean(profile[:, :, 4:8], axis=2) - np.nanmean(profile[:, :, 13:17], axis=2)) * 1000,
        np.einsum('snd,d->sn', shape, load.PC1.to_numpy()),
        np.einsum('snd,d->sn', shape, load.PC2.to_numpy()),
    ], axis=2)
    regions = atlas.region.to_numpy(str)
    names = np.unique(regions)
    assert np.array_equal(names, dk_atlas.region.to_numpy(str))
    node, dk = mean_maps(per_subject, regions)
    maps = atlas[['node_position', 'region', 'hemisphere', 'fsaverage_vertex_id']].copy()
    for k, name in enumerate(OUTCOMES):
        maps[name] = node[:, k]
    maps.to_csv(HERE / 'baseline_node_maps.csv', index=False)
    dkmap = pd.DataFrame({'region': names, **{name: dk[:, k] for k, name in enumerate(OUTCOMES)}})
    dkmap.to_csv(HERE / 'baseline_dk_maps.csv', index=False)
    # Bootstrap the 37 participants once per draw and reuse indices across outcomes.
    rng = np.random.default_rng(20261206)
    draws = rng.integers(0, 37, size=(N_BOOT, 37))
    boot_node = np.empty((N_BOOT, 4687, 3), np.float32)
    boot_dk = np.empty((N_BOOT, 68, 3), np.float32)
    for b, ix in enumerate(draws):
        boot_node[b], boot_dk[b] = mean_maps(per_subject[ix], regions)
    np.savez_compressed(HERE / 'baseline_bootstrap_indices.npz',
                        subject_ids=cohort['ids'][young], indices=draws)
    xyz, cen = sphere_coords(atlas, regions)
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209 + i)).as_matrix()
                 for i in range(N_SPIN)]
    rows = []
    for level, tab, values, boots, coords, hemis in [
        ('node', atlas, node, boot_node, xyz, atlas.hemisphere.to_numpy(str)),
        ('dk', dk_atlas, dk, boot_dk, cen, dk_atlas.hemisphere.to_numpy(str)),
    ]:
        controls = tab[['mean_local_thickness_mm', 'template_sulc']].to_numpy(float) if level == 'node' else np.stack([
            atlas.groupby('region').mean_local_thickness_mm.mean().loc[names].to_numpy(),
            atlas.groupby('region').template_sulc.mean().loc[names].to_numpy()], axis=1)
        for j, outcome in enumerate(OUTCOMES):
            y = values[:, j]
            for label_col, atlas_name in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
                labs = tab[label_col].to_numpy(object)
                res = test(y, labs, controls, atlas_name + '_omnibus', coords, hemis, rotations)
                rows.append(dict(level=level, outcome=outcome, atlas=atlas_name, test='omnibus',
                                 class_name='', ci95_low=np.nan, ci95_high=np.nan, q_BH_64=np.nan, **res))
                for typ in sorted(set(labs) - {np.nan, 'mixed'}, key=str):
                    sel = labs == typ
                    if not sel.any():
                        continue
                    draw_means = np.nanmean(boots[:, sel, j], axis=1)
                    rows.append(dict(level=level, outcome=outcome, atlas=atlas_name, test='class_mean',
                                     class_name=typ, metric='mean', estimate=float(np.nanmean(y[sel])),
                                     ci95_low=float(np.nanpercentile(draw_means, 2.5)),
                                     ci95_high=float(np.nanpercentile(draw_means, 97.5)),
                                     spin_p=np.nan, q_BH_64=np.nan, n_spatial_units=int(sel.sum()),
                                     n_unique_spins=np.nan, null_median=np.nan))
            x = tab.layer_iv_fraction.to_numpy(float) if level == 'node' else tab.layer_iv_fraction_mean.to_numpy(float)
            for spec in ('iv_spearman', 'iv_partial'):
                res = test(y, x, controls, spec, coords, hemis, rotations)
                rows.append(dict(level=level, outcome=outcome, atlas='layer_iv', test=spec,
                                 class_name='', ci95_low=np.nan, ci95_high=np.nan, q_BH_64=np.nan, **res))
            print(level, outcome, 'done', flush=True)
    result = pd.DataFrame(rows)
    assert len(result.loc[result.spin_p.notna()]) == 24
    result.to_csv(HERE / 'baseline_results.csv', index=False)
    (HERE / 'baseline_metadata.json').write_text(json.dumps({
        'step': 2, 'plan_commit': '3a64986', 'n_young': 37,
        'subject_bootstrap_draws': N_BOOT, 'bootstrap_seed': 20261206,
        'spins': N_SPIN, 'spin_seed': 20261209,
        'figure3_loadings_source': str(FIG3),
        'q_status': 'pending joint 64-test BH-FDR after Step 3',
    }, indent=2) + '\n')
    print('Wrote', len(result), 'result rows, 24 spin tests', flush=True)


if __name__ == '__main__':
    main()
