"""A10 post-hoc amendment 2: fixed-atlas sensitivity maps and 152 spin tests."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.normative_pcan.aging_T.a10.scripts.run_baseline import sphere_coords, test, residual_rank
from analysis_results.figure6_modeling import v4z
from analysis_results.figure6_modeling.r9_node_strata import node_fit
from analysis_results.figure6_modeling.v2sim.analyze import load_c, load_sim, subset
from analysis_results.figure6_modeling.v2sim.common import nodes
from analysis_results.figure6_modeling.v2sim.posthoc import COND

BASE = ('depth_contrast', 'fig3_gradient', 'fig3_boundaries_middle')
AGING = ('pc1_delta', 'r9_a_slope', 'r9_b_slope', 'pc2_delta', 'pc3_delta')
ALL = BASE + AGING


def r9_fit_bands(y, c, weights=None):
    """R9 node models with the amendment's 20–40 / 60–80 depth bands."""
    from analysis_results.figure6_modeling import depth_contrast_r9 as r9
    yy = np.where(np.isfinite(y).all(-1, keepdims=True), y, np.nan)
    o, i, R = r9.contrast(yy, np.arange(4, 9), np.arange(12, 17))
    C, R = (o - i) * r9.UNIT, R * r9.UNIT
    T = c['thick']
    V = np.isfinite(C) & np.isfinite(T)
    W = (V * (np.ones(len(y)) if weights is None else weights)[:, None]).T
    n, N = C.shape
    a = np.broadcast_to(c['age'][:, None] / 10, (n, N))
    f = np.broadcast_to((c['sex'] == 2).astype(float)[:, None], (n, N))
    cols = [np.ones((n, N)), a, f, np.nan_to_num(T)]
    yv = np.nan_to_num(C).T
    out = {}
    for model, extra in (('A', []), ('B', [np.nan_to_num(R)])):
        X = np.stack(cols + extra, -1).transpose(1, 0, 2)
        XtX = np.einsum('nik,ni,nil->nkl', X, W, X)
        Xty = np.einsum('nik,ni,ni->nk', X, W, yv)
        out[model] = np.linalg.solve(XtX, Xty[..., None])[:, 1, 0]
    return out


def profiles_to_baseline(y, load):
    young = y.copy()
    young[~np.isfinite(young).all(axis=2)] = np.nan
    centered = young - np.nanmean(young, axis=2, keepdims=True)
    shape = centered - load.pca_feature_mean.to_numpy()[None, None, :]
    return np.nanmean(np.stack([
        (np.nanmean(young[:, :, 4:8], 2) - np.nanmean(young[:, :, 13:17], 2)) * 1000,
        np.einsum('snd,d->sn', shape, load.PC1.to_numpy()),
        np.einsum('snd,d->sn', shape, load.PC2.to_numpy()),
    ], axis=-1), axis=0)


def residualize(y, thick):
    good = np.isfinite(y) & np.isfinite(thick)
    out = np.full_like(y, np.nan, dtype=float)
    x = np.column_stack([np.ones(good.sum()), thick[good]])
    out[good] = y[good] - x @ np.linalg.lstsq(x, y[good], rcond=None)[0]
    return out


def dk_average(arr, rid):
    return np.stack([np.nanmean(arr[rid == k], axis=0) for k in range(68)])


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    names = np.unique(atlas.region.to_numpy(str))
    rid = np.searchsorted(names, atlas.region.to_numpy(str))
    assert np.array_equal(names, dk_atlas.region.to_numpy(str))
    base = pd.read_csv(HERE / 'baseline_node_maps.csv')[list(BASE)].to_numpy(float)
    aging = pd.read_csv(HERE / 'aging_node_maps.csv')[list(AGING)].to_numpy(float)
    mainmap = np.column_stack([base, aging])
    assert mainmap.shape == (4687, 8)
    c = load_c()
    keep = nodes().in_mask.to_numpy(bool)
    c5 = subset(c, keep)
    young = ~c['older']
    assert young.sum() == 37 and len(c['ids']) == 193 and keep.sum() == 4517
    thick_young = np.nanmean(c['thick'][young], axis=0)
    thick_all = np.nanmean(c['thick'], axis=0)
    # S1: node and DK thickness use their respective analysis cohort.
    s1_node = np.stack([residualize(mainmap[:, j], thick_young if j < 3 else thick_all)
                        for j in range(8)], axis=1)
    main_dk = dk_average(mainmap, rid)
    s1_dk = np.stack([residualize(main_dk[:, j], dk_average(thick_young if j < 3 else thick_all, rid))
                      for j in range(8)], axis=1)
    # S2: alternate depth bands; PC outcomes are inapplicable.
    s2_node = np.full((4687, 3), np.nan)
    yyoung = c['y'][young].astype(float)
    yyoung[~np.isfinite(yyoung).all(axis=2)] = np.nan
    s2_node[:, 0] = np.nanmean((np.nanmean(yyoung[:, :, 4:9], 2) -
                               np.nanmean(yyoung[:, :, 12:17], 2)) * 1000, axis=0)
    s2_fit = r9_fit_bands(c5['y'].astype(float), c5)
    s2_node[keep, 1], s2_node[keep, 2] = s2_fit['A'], s2_fit['B']
    s2_dk = dk_average(s2_node, rid)
    # S3: use V2's saved profiles and saved A8/R9 maps; never rerun forward simulation.
    sim = load_sim(c5['ids'], COND, keep)
    obs = c5['y'].astype(float).copy()
    miss = ~np.isfinite(sim) | ~np.isfinite(obs)
    obs[miss], sim[miss] = np.nan, np.nan
    load = pd.read_csv('/mnt/newStor/paros/paros_WORK/xintong/results/figure3_depth_thickness_coverage95/tables/figure3B_pca_loadings.csv')
    s3_node = np.full((4687, 8), np.nan)
    s3_node[keep, :3] = profiles_to_baseline(obs[young], load) - profiles_to_baseline(sim[young], load)
    b = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/v2_simulation/posthoc/b_node_maps.csv')
    assert np.array_equal(b.node_index, np.flatnonzero(keep))
    for col, j in [('PC1_delta_teq', 3), ('R9_A_slope', 4), ('PC2_delta_teq', 6), ('PC3_delta_teq', 7)]:
        s3_node[keep, j] = b[f'{col}_obs'] - b[f'{col}_sim']
    ob = node_fit(obs, c5, np.ones(len(c5['ids'])))['B']
    si = node_fit(sim, c5, np.ones(len(c5['ids'])))['B']
    s3_node[keep, 5] = ob - si
    s3_dk = dk_average(s3_node, rid)
    masks = {'S1': (s1_node, s1_dk, ALL),
             'S2': (s2_node, s2_dk, ('depth_contrast', 'r9_a_slope', 'r9_b_slope')),
             'S3': (s3_node, s3_dk, ALL)}
    xyz, cen = sphere_coords(atlas, atlas.region.to_numpy(str))
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209 + i)).as_matrix() for i in range(1000)]
    rows = []
    for sens, (node, dk, outcomes) in masks.items():
        for level, tab, vals, coords, hemis in [
            ('node', atlas, node, xyz, atlas.hemisphere.to_numpy(str)),
            ('dk', dk_atlas, dk, cen, dk_atlas.hemisphere.to_numpy(str))]:
            thickness = thick_young if level == 'node' else dk_average(thick_young, rid)
            # S1's partial IV test controls sulc only; others use both covariates.
            sulc = atlas.template_sulc.to_numpy(float) if level == 'node' else dk_average(atlas.template_sulc.to_numpy(float), rid)
            for j, outcome in enumerate(outcomes):
                thick = (thick_young if outcome in BASE else thick_all) if level == 'node' else dk_average(thick_young if outcome in BASE else thick_all, rid)
                controls = np.stack([thick, sulc], axis=1)
                for col, name in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
                    r = test(vals[:, j], tab[col].to_numpy(object), controls, name + '_omnibus', coords, hemis, rotations)
                    rows.append(dict(sensitivity=sens, level=level, outcome=outcome, atlas=name, test='omnibus', **r))
                x = tab.layer_iv_fraction.to_numpy(float) if level == 'node' else tab.layer_iv_fraction_mean.to_numpy(float)
                for spec in ('iv_spearman', 'iv_partial'):
                    cc = sulc[:, None] if sens == 'S1' and spec == 'iv_partial' else controls
                    r = test(vals[:, j], x, cc, spec, coords, hemis, rotations)
                    rows.append(dict(sensitivity=sens, level=level, outcome=outcome, atlas='layer_iv', test=spec, **r))
                print(sens, level, outcome, flush=True)
    results = pd.DataFrame(rows)
    assert len(results) == 152 and results.spin_p.notna().all()
    results['q_BH_sensitivity152'] = multipletests(results.spin_p, method='fdr_bh')[1]
    results['post_hoc'] = True
    results.to_csv(HERE / 'sensitivity_results.csv', index=False)
    # S4: the full primary maps, simple and joint thickness+sulc partial correlations.
    s4 = []
    x = dk_atlas.layer_iv_fraction_mean.to_numpy(float)
    sulc = dk_average(atlas.template_sulc.to_numpy(float), rid)
    for j, outcome in enumerate(ALL):
        y = main_dk[:, j]
        thick = dk_average(thick_young if j < 3 else thick_all, rid)
        controls = np.stack([thick, sulc], axis=1)
        for spec in ('iv_spearman', 'iv_partial'):
            def rho(mask):
                if spec == 'iv_spearman':
                    return float(spearmanr(x[mask], y[mask]).statistic)
                xr = residual_rank(x[mask], controls[mask]); yr = residual_rank(y[mask], controls[mask])
                return float(np.corrcoef(xr, yr)[0, 1])
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(controls).all(axis=1)
            full = rho(valid)
            loo = np.array([rho(valid & (np.arange(68) != k)) for k in range(68)])
            impact = int(np.argmax(np.abs(np.abs(loo) - abs(full))))
            s4.append(dict(outcome=outcome, test=spec, rho_full=full, rho_min=float(loo.min()),
                           rho_max=float(loo.max()), most_influential_region=names[impact],
                           rho_without_region=float(loo[impact]), post_hoc=True))
    pd.DataFrame(s4).to_csv(HERE / 'sensitivity_dk_loo.csv', index=False)
    for sens, (node, dk, outcomes) in masks.items():
        pd.DataFrame({'node_position': atlas.node_position, **dict(zip(outcomes, node.T))}).to_csv(HERE / f'sensitivity_{sens}_node_maps.csv', index=False)
        pd.DataFrame({'region': names, **dict(zip(outcomes, dk.T))}).to_csv(HERE / f'sensitivity_{sens}_dk_maps.csv', index=False)
    (HERE / 'sensitivity_metadata.json').write_text(json.dumps({
        'status': 'post hoc', 'amendment_commit': 'd35c5e8', 'spin_count': 1000,
        'bh_family': 152, 's3_saved_condition': COND, 's3_nodes': int(keep.sum()),
        's3_excluded_nodes': int((~keep).sum())}, indent=2) + '\n')


if __name__ == '__main__':
    main()
