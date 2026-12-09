"""A10 Step 3: exploratory aging maps, subject CIs, and the frozen spin tests."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.normative_pcan.aging_T.a10.scripts.run_baseline import sphere_coords, test
from analysis_results.figure6_modeling.r9_node_strata import node_fit
from analysis_results.figure6_modeling.v2sim.analyze import load_c, subset
from analysis_results.figure6_modeling.v2sim.common import nodes

NAMES = ('pc1_delta', 'r9_a_slope', 'r9_b_slope', 'pc2_delta', 'pc3_delta')


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    regions = atlas.region.to_numpy(str)
    names = np.unique(regions)
    rid = np.searchsorted(names, regions)
    assert np.array_equal(names, dk_atlas.region.to_numpy(str))
    a8 = pd.read_csv(HERE.parent / 'a8_node_delta_bootstrap.csv')
    assert np.array_equal(a8.node_position, atlas.node_position)
    keep = nodes().in_mask.to_numpy(bool)
    c = subset(load_c(), keep)
    slopes = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/r9_node_strata/node_slopes.csv')
    assert np.array_equal(slopes.node_index, np.flatnonzero(keep))
    point = np.full((len(atlas), 5), np.nan)
    point[:, 0] = a8.PC1_delta_T_equivalent
    point[:, 3] = a8.PC2_delta_T_equivalent
    point[:, 4] = a8.PC3_delta_T_equivalent
    point[keep, 1] = slopes.slope_A
    point[keep, 2] = slopes.slope_B
    dk = np.stack([np.nanmean(point[rid == k], axis=0) for k in range(68)])
    pd.DataFrame({'node_position': atlas.node_position, **dict(zip(NAMES, point.T))}).to_csv(HERE / 'aging_node_maps.csv', index=False)
    pd.DataFrame({'region': names, **dict(zip(NAMES, dk.T))}).to_csv(HERE / 'aging_dk_maps.csv', index=False)

    # A8 draws are kept in their original stratified order. Remove only a draw's outlier values.
    boot_node = np.full((2000, len(atlas), 5), np.nan, np.float32)
    bad = np.zeros(3, int)
    for b in range(2000):
        with np.load(HERE.parent / 'a8_bootstrap' / f'draw_{b:04d}.npz') as z:
            arr = z['delta_teq'].astype(np.float32)
        assert arr.shape == (len(atlas), 3)
        bad += np.sum(np.abs(arr) > 20, axis=0)
        arr[np.abs(arr) > 20] = np.nan
        boot_node[b, :, [0, 3, 4]] = arr.T
        if b % 400 == 0:
            print('A8', b, flush=True)
    # Preserve R9's original participant-bootstrap seed and sample size.
    rng = np.random.default_rng(1969)
    draw_indices = rng.integers(0, len(c['ids']), size=(2000, len(c['ids'])))
    np.savez_compressed(HERE / 'r9_bootstrap_indices.npz', subject_ids=c['ids'], indices=draw_indices)
    y = c['y'].astype(float)
    for b, ix in enumerate(draw_indices):
        w = np.bincount(ix, minlength=len(c['ids'])).astype(float)
        fit = node_fit(y, c, w)
        boot_node[b, keep, 1] = fit['A']
        boot_node[b, keep, 2] = fit['B']
        if b % 100 == 0:
            print('R9', b, flush=True)
    boot_dk = np.stack([np.nanmean(boot_node[:, rid == k, :], axis=1) for k in range(68)], axis=1)
    xyz, cen = sphere_coords(atlas, regions)
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209 + i)).as_matrix() for i in range(1000)]
    rows = []
    for level, tab, values, boots, coords, hemis in [
        ('node', atlas, point, boot_node, xyz, atlas.hemisphere.to_numpy(str)),
        ('dk', dk_atlas, dk, boot_dk, cen, dk_atlas.hemisphere.to_numpy(str))]:
        controls = tab[['mean_local_thickness_mm', 'template_sulc']].to_numpy(float) if level == 'node' else np.stack([
            atlas.groupby('region').mean_local_thickness_mm.mean().loc[names].to_numpy(),
            atlas.groupby('region').template_sulc.mean().loc[names].to_numpy()], axis=1)
        for j, outcome in enumerate(NAMES):
            v = values[:, j]
            for col, aname in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
                labels = tab[col].to_numpy(object)
                r = test(v, labels, controls, aname + '_omnibus', coords, hemis, rotations)
                rows.append(dict(level=level, outcome=outcome, atlas=aname, test='omnibus', class_name='',
                                 ci95_low=np.nan, ci95_high=np.nan, q_BH_64=np.nan, **r))
                for typ in sorted(set(labels) - {'mixed'}, key=str):
                    sel = labels == typ
                    if not sel.any():
                        continue
                    vals = np.nanmean(boots[:, sel, j], axis=1)
                    rows.append(dict(level=level, outcome=outcome, atlas=aname, test='class_mean', class_name=typ,
                                     metric='mean', estimate=float(np.nanmean(v[sel])),
                                     ci95_low=float(np.nanpercentile(vals, 2.5)),
                                     ci95_high=float(np.nanpercentile(vals, 97.5)),
                                     spin_p=np.nan, q_BH_64=np.nan, n_spatial_units=int(sel.sum()),
                                     n_unique_spins=np.nan, null_median=np.nan))
            x = tab.layer_iv_fraction.to_numpy(float) if level == 'node' else tab.layer_iv_fraction_mean.to_numpy(float)
            for spec in ('iv_spearman', 'iv_partial'):
                r = test(v, x, controls, spec, coords, hemis, rotations)
                rows.append(dict(level=level, outcome=outcome, atlas='layer_iv', test=spec, class_name='',
                                 ci95_low=np.nan, ci95_high=np.nan, q_BH_64=np.nan, **r))
            print(level, outcome, 'spin done', flush=True)
    result = pd.DataFrame(rows)
    baseline = pd.read_csv(HERE / 'baseline_results.csv')
    assert result.spin_p.notna().sum() == 40 and baseline.spin_p.notna().sum() == 24
    from statsmodels.stats.multitest import multipletests
    ps = np.r_[baseline.spin_p.dropna().to_numpy(), result.spin_p.dropna().to_numpy()]
    qs = multipletests(ps, method='fdr_bh')[1]
    baseline.loc[baseline.spin_p.notna(), 'q_BH_64'] = qs[:24]
    result.loc[result.spin_p.notna(), 'q_BH_64'] = qs[24:]
    baseline.to_csv(HERE / 'baseline_results.csv', index=False)
    result.to_csv(HERE / 'aging_results.csv', index=False)
    (HERE / 'aging_metadata.json').write_text(json.dumps({'step': 3, 'n_cn': len(c['ids']),
        'r9_bootstrap_draws': 2000, 'r9_bootstrap_seed': 1969, 'a8_draws': 2000,
        'a8_abs_delta_gt20_removed': bad.tolist(), 'spin_count': 1000,
        'spin_seed': 20261209, 'fdr_family': 64}, indent=2) + '\n')


if __name__ == '__main__':
    main()
