"""A10 amendment 3 (post hoc): re-run every spin test with p < 0.01 using 10,000 rotations.

Inputs are the saved maps of Step 2, Step 3 and Amendment 2; test statistics, masks and controls are rebuilt exactly as
in run_baseline.py, run_aging.py and run_sensitivity.py. Rotation i uses default_rng(20261209 + i); the first 1,000
reproduce the original p (asserted). Original files are not modified; output: amendment3_spin10k.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.normative_pcan.aging_T.a10.scripts import run_baseline as rb  # noqa: E402
from analysis_results.figure6_modeling.v2sim.analyze import load_c  # noqa: E402

BASE = ('depth_contrast', 'fig3_gradient', 'fig3_boundaries_middle')
N_NEW = 10_000


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    regions = atlas.region.to_numpy(str)
    names = np.unique(regions)
    rid = np.searchsorted(names, regions)
    dkavg = lambda a: np.stack([np.nanmean(a[rid == k], axis=0) for k in range(68)])  # noqa: E731
    xyz, cen = rb.sphere_coords(atlas, regions)
    rot = [Rotation.random(random_state=np.random.default_rng(20261209 + i)).as_matrix() for i in range(N_NEW)]
    lvl = {'node': (atlas, xyz), 'dk': (dk_atlas, cen)}
    ctrl_main = {'node': atlas[['mean_local_thickness_mm', 'template_sulc']].to_numpy(float),
                 'dk': np.stack([atlas.groupby('region').mean_local_thickness_mm.mean().loc[names].to_numpy(),
                                 atlas.groupby('region').template_sulc.mean().loc[names].to_numpy()], axis=1)}
    c = load_c()
    young = ~c['older']
    th = {'young': np.nanmean(c['thick'][young], axis=0), 'all': np.nanmean(c['thick'], axis=0)}
    sulc = {'node': atlas.template_sulc.to_numpy(float), 'dk': dkavg(atlas.template_sulc.to_numpy(float))}

    fams = {'primary64': pd.concat([pd.read_csv(HERE / 'baseline_results.csv').assign(step='2'),
                                    pd.read_csv(HERE / 'aging_results.csv').assign(step='3')]),
            'sensitivity152': pd.read_csv(HERE / 'sensitivity_results.csv')}
    fams['primary64'] = fams['primary64'][fams['primary64'].spin_p.notna()].reset_index(drop=True)
    maps = {('2', l): pd.read_csv(HERE / f'baseline_{"node" if l == "node" else "dk"}_maps.csv') for l in lvl}
    maps.update({('3', l): pd.read_csv(HERE / f'aging_{"node" if l == "node" else "dk"}_maps.csv') for l in lvl})
    for s in ('S1', 'S2', 'S3'):
        for l in lvl:
            maps[(s, l)] = pd.read_csv(HERE / f'sensitivity_{s}_{"node" if l == "node" else "dk"}_maps.csv')

    out = []
    for fam, df in fams.items():
        qcol = 'q_BH_64' if fam == 'primary64' else 'q_BH_sensitivity152'
        if fam == 'primary64':
            df[qcol] = multipletests(df.spin_p, method='fdr_bh')[1]   # identical to the saved joint q (checked below)
        p10 = df.spin_p.to_numpy(float).copy()
        rerun = np.flatnonzero(df.spin_p < .01)
        for i in rerun:
            r = df.iloc[i]
            tab, coords = lvl[r.level]
            key = r.step if fam == 'primary64' else r.sensitivity
            y = maps[(key, r.level)][r.outcome].to_numpy(float)
            spec = r.atlas + '_omnibus' if r.test == 'omnibus' else r.test
            if r.atlas == 'layer_iv':
                x = tab.layer_iv_fraction.to_numpy(float) if r.level == 'node' else tab.layer_iv_fraction_mean.to_numpy(float)
            else:
                x = tab['economo_type' if r.atlas == 'economo' else 'mesulam_level'].to_numpy(object)
            if fam == 'primary64':
                cc = ctrl_main[r.level]
            else:
                t = th['young' if r.outcome in BASE else 'all']
                cc = np.stack([t if r.level == 'node' else dkavg(t), sulc[r.level]], axis=1)
                if r.sensitivity == 'S1' and r.test == 'iv_partial':
                    cc = sulc[r.level][:, None]
            hemis = tab.hemisphere.to_numpy(str)
            rb.SPIN_CACHE.clear()
            old = rb.test(y, x, cc, spec, coords, hemis, rot[:1000])
            assert np.isclose(old['spin_p'], r.spin_p) and np.isclose(old['estimate'], r.estimate), (fam, i, old, r.spin_p)
            rb.SPIN_CACHE.clear()
            new = rb.test(y, x, cc, spec, coords, hemis, rot)
            p10[i] = new['spin_p']
            print(fam, r.level, r.outcome, r.atlas, r.test, r.spin_p, '->', new['spin_p'], flush=True)
        q10 = multipletests(p10, method='fdr_bh')[1]
        for i in range(len(df)):
            r = df.iloc[i]
            out.append(dict(family=fam, source=('step ' + r.step) if fam == 'primary64' else r.sensitivity,
                            level=r.level, outcome=r.outcome, atlas=r.atlas, test=r.test, metric=r.metric,
                            estimate=r.estimate, n_spatial_units=r.n_spatial_units, p_spin_1000=r.spin_p,
                            q_1000=r[qcol], rerun_10000=i in set(rerun),
                            p_spin_10000=p10[i] if i in set(rerun) else np.nan, q_with_10000=q10[i],
                            post_hoc=fam != 'primary64'))
    res = pd.DataFrame(out)
    saved = pd.concat([pd.read_csv(HERE / 'baseline_results.csv'), pd.read_csv(HERE / 'aging_results.csv')]).q_BH_64.dropna()
    assert np.allclose(np.sort(res[res.family == 'primary64'].q_1000), np.sort(saved))
    res.to_csv(HERE / 'amendment3_spin10k.csv', index=False)
    print(res[res.rerun_10000].round(5).to_string())


if __name__ == '__main__':
    main()
