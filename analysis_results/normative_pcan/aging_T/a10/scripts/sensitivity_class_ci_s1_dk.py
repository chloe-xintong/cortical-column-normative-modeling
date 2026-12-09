"""Fix (FIX_S1_DK_CI_2026-12-08.md): S1 DK-level class-mean CIs with the point estimate's order of operations.

Per draw: unresidualised node map -> DK average -> residualise across 68 regions on DK-averaged thickness.
Same draws as sensitivity_class_ci.py. Writes sensitivity_class_means_S1_dk_fixed.csv; nothing else is changed.
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.normative_pcan.aging_T.a10.scripts.run_sensitivity import (  # noqa: E402
    BASE, ALL, dk_average, residualize)
from analysis_results.figure6_modeling.r9_node_strata import node_fit  # noqa: E402
from analysis_results.figure6_modeling.v2sim.analyze import load_c, subset  # noqa: E402
from analysis_results.figure6_modeling.v2sim.common import nodes  # noqa: E402


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    names = np.unique(atlas.region.to_numpy(str))
    rid = np.searchsorted(names, atlas.region.to_numpy(str))
    keep = nodes().in_mask.to_numpy(bool)
    c = load_c(); c5 = subset(c, keep)
    young = ~c['older']
    th = {o: dk_average(np.nanmean(c['thick'][young] if o in BASE else c['thick'], axis=0), rid) for o in ALL}
    load = pd.read_csv('/mnt/newStor/paros/paros_WORK/xintong/results/figure3_depth_thickness_coverage95/tables/figure3B_pca_loadings.csv')
    y = c['y'][young].astype(float)
    y[~np.isfinite(y).all(-1)] = np.nan
    shape = y - np.nanmean(y, 2, keepdims=True) - load.pca_feature_mean.to_numpy()[None, None, :]
    raw = np.stack([(np.nanmean(y[:, :, 4:8], 2) - np.nanmean(y[:, :, 13:17], 2)) * 1000,
                    np.einsum('snd,d->sn', shape, load.PC1.to_numpy()),
                    np.einsum('snd,d->sn', shape, load.PC2.to_numpy())], -1)
    idx = np.load(HERE / 'baseline_bootstrap_indices.npz')['indices']
    r9idx = np.load(HERE / 'r9_bootstrap_indices.npz')['indices']
    s1dk = lambda node, o: residualize(dk_average(node, rid), th[o])  # noqa: E731

    # Check: the corrected procedure on the full-sample maps reproduces the saved S1 DK point map.
    saved = pd.read_csv(HERE / 'sensitivity_S1_dk_maps.csv')
    base_node = pd.read_csv(HERE / 'baseline_node_maps.csv')
    aging_node = pd.read_csv(HERE / 'aging_node_maps.csv')
    for o in ALL:
        node = (base_node if o in BASE else aging_node)[o].to_numpy(float)
        assert np.allclose(s1dk(node, o), saved[o], equal_nan=True), o

    specs = []
    for col, aname in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
        for typ in sorted(set(dk_atlas[col].dropna()) - {'mixed'}):
            sel = dk_atlas[col].eq(typ).to_numpy()
            for o in ALL:
                specs.append((aname, typ, o, sel))
    series = {k[:3]: np.full(2000, np.nan) for k in specs}

    def record(b, o, node):
        dk = s1dk(node, o)
        for aname, typ, oo, sel in specs:
            if oo == o:
                series[(aname, typ, oo)][b] = np.nanmean(dk[sel])

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for b in range(2000):
            ba = np.nanmean(raw[idx[b]], axis=0)
            for j, o in enumerate(BASE):
                record(b, o, ba[:, j])
            with np.load(HERE.parent / 'a8_bootstrap' / f'draw_{b:04d}.npz') as z:
                a8 = z['delta_teq'].astype(float)
            a8[np.abs(a8) > 20] = np.nan                       # as in sensitivity_class_ci.py
            for j, o in [(0, 'pc1_delta'), (1, 'pc2_delta'), (2, 'pc3_delta')]:
                record(b, o, a8[:, j])
            if b % 500 == 0:
                print('baseline/A8', b, flush=True)
        for b, draw in enumerate(r9idx):
            w = np.bincount(draw, minlength=len(c5['ids'])).astype(float)
            fit = node_fit(c5['y'].astype(float), c5, w)
            for m, o in [('A', 'r9_a_slope'), ('B', 'r9_b_slope')]:
                node = np.full(4687, np.nan); node[keep] = fit[m]
                record(b, o, node)
            if b % 250 == 0:
                print('R9', b, flush=True)

    out = []
    for aname, typ, o, sel in specs:
        a = series[(aname, typ, o)]
        out.append(dict(sensitivity='S1', level='dk', atlas=aname, class_name=typ, outcome=o,
                        estimate=float(saved.loc[sel, o].mean()), ci95_low=np.nanpercentile(a, 2.5),
                        ci95_high=np.nanpercentile(a, 97.5), n_spatial_units=int(sel.sum()),
                        n_bootstrap_draws=int(np.isfinite(a).sum()), post_hoc=True, fix='FIX_S1_DK_CI_2026-12-08'))
    res = pd.DataFrame(out)
    res['estimate_in_ci'] = (res.estimate >= res.ci95_low) & (res.estimate <= res.ci95_high)
    res.to_csv(HERE / 'sensitivity_class_means_S1_dk_fixed.csv', index=False)
    print(res.round(4).to_string(index=False))
    print('all estimates inside CI:', bool(res.estimate_in_ci.all()), int(res.estimate_in_ci.sum()), '/', len(res))


if __name__ == '__main__':
    main()
