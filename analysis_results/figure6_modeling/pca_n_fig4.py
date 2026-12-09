"""Fig 4 data for PCA-N: per-value T/Z, node SD map, normative centile curves. No new model or test.

Re-runs the saved PCA-N steps (pca_n.young_loo, pca_n.older_z) unchanged and keeps the per-value arrays that
pca_n.py summarises; asserts that the summaries reproduce outputs/pca_n/*.csv. Adds two descriptive products:
  - node_sd.csv: residual SD of the selected young model C1 (all 37 young, pooled 5 mm), per node and PC
  - centile_curves.csv / centile_points.csv: Z2 (all 193 CN, as used for A8) PC1 centiles at 3 nodes chosen by
    thickness percentile (rule in SELECTION below)
Run from repo root: python -m analysis_results.figure6_modeling.pca_n_fig4
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from analysis_results.figure6_modeling import pca_n, task4, task6, v4z

OUT = pca_n.ROOT / 'pca_n_fig4'
SAVED = pca_n.ROOT / 'pca_n'
CENTILES = (5, 25, 50, 75, 95)
SELECTION = ('Nodes with usable data in all 193 CN; node thickness = mean local thickness over the 193 CN; '
             'for P10, P50 and P90 of that distribution, the node whose thickness is closest to the percentile.')


def main():
    OUT.mkdir(exist_ok=True)
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')
    young, older = np.flatnonzero(~c['older']), np.flatnonzero(c['older'])
    mu = pca_n.node_mean(ly[young]); P, _ = pca_n.pca_basis(ly[young] - mu)
    assert np.allclose(P, pd.read_csv(SAVED / 'basis_loadings.csv')[['PC1', 'PC2', 'PC3']].to_numpy())

    # young LOO (C1/C2/C3) and older Z2 OOF, unchanged
    loo, _ = pca_n.young_loo(c, ly, young)
    cal = pd.DataFrame([pca_n.calib_row(loo[f'{k}_z'][..., j], candidate=k, pc=j + 1)
                        for k in ('C1', 'C2', 'C3') for j in range(3)])
    ref = pd.read_csv(SAVED / 'young_loo_calibration_by_pc.csv')
    assert np.allclose(cal.coverage_pm2, ref.coverage_pm2) and np.allclose(cal.upper_tail, ref.upper_tail)
    z = pca_n.older_z(c, ly, P)
    bands = np.array([v4z.age_band(a) for a in c['age'][older]])
    zc = pd.DataFrame([pca_n.calib_row(z[older][bands == ab][..., j], age_band=ab, pc=j + 1)
                       for ab in pca_n.OLDER_BANDS for j in range(3)])
    ref = pd.read_csv(SAVED / 'older_z_calibration_by_ageband_pc.csv')
    assert np.allclose(zc.coverage_pm2, ref.coverage_pm2) and np.allclose(zc.lower_tail, ref.lower_tail)
    np.savez_compressed(OUT / 'per_value.npz', young_loo_C1_T=loo['C1_z'].astype('f4'),
                        older_Z2=z[older].astype('f4'), older_age_band=bands, young_ids=c['ids'][young],
                        older_ids=c['ids'][older])

    # node SD of the selected young model (C1, all 37 young)
    S = ly @ P
    xy = pca_n.young_design(c, young)
    fit = task4.pool_with_weights(task4.fit_profiles(S[young], xy, 'raw', centered=True), c['weights'], False, 'none')
    meta = task6.load(False)['metadata']
    sd = pd.DataFrame({'node': np.arange(S.shape[1]), 'hemisphere': meta['hemisphere'].to_numpy(),
                       **{f'PC{j + 1}_sd': np.sqrt(fit.variance[:, j]) for j in range(3)}})
    sd.to_csv(OUT / 'node_sd.csv', index=False)

    # Z2 on all 193 CN (as A8 point estimate), PC1 centiles at three nodes
    knots = v4z.spline_knots(c['age'])
    allr = np.arange(len(c['ids']))
    model = v4z.fit_candidate(S, v4z.design(c, allr, 'Z2', knots), c['age'], c['weights'], hetero=True, scale='raw')
    complete = np.isfinite(S[..., 0]).all(0) & np.isfinite(c['thick']).all(0)
    th = np.where(complete, np.nanmean(c['thick'], 0), np.nan)
    pick = {}
    for p in (10, 50, 90):
        target = np.nanpercentile(th, p)
        pick[p] = int(np.nanargmin(np.abs(th - target)))
    grid = np.linspace(c['age'].min(), c['age'].max(), 101)
    pfem = float(np.mean(c['sex'] == 2))
    labels = (meta['hemisphere'].astype(str) + '_' + meta['dk_label_name'].astype(str)).to_numpy()
    rows, pts = [], []
    for p, k in pick.items():
        b = np.polyfit(c['age'], c['thick'][:, k], 1)                     # node thickness as a linear function of age
        x = np.zeros((len(grid), S.shape[1], 5))
        x[..., 0] = 1
        x[..., 1:3] = v4z.natural_spline(grid, knots)[:, None, :]
        x[..., 3] = pfem                                                  # sex at the sample proportion
        x[..., 4] = np.polyval(b, grid)[:, None]
        loc, scale2, df = task4.predict_depths(model['fit'], x)
        scale2 = scale2 * np.exp(model['gamma'][None] * ((grid / 10)[:, None, None] - model['abar'][None]))
        for q in CENTILES:
            rows += [dict(percentile=p, node=k, region=labels[k], age=a, centile=q,
                          value=loc[i, k, 0] + student_t.ppf(q / 100, df[k, 0] if np.ndim(df) else df)
                          * np.sqrt(scale2[i, k, 0])) for i, a in enumerate(grid)]
        pts += [dict(percentile=p, node=k, region=labels[k], age=a, pc1=s, older=o)
                for a, s, o in zip(c['age'], S[:, k, 0], c['older'])]
    pd.DataFrame(rows).to_csv(OUT / 'centile_curves.csv', index=False)
    pd.DataFrame(pts).to_csv(OUT / 'centile_points.csv', index=False)
    (OUT / 'run_metadata.json').write_text(json.dumps({
        'purpose': 'Fig 4 panels; reproduces outputs/pca_n summaries (asserted), no new model or test',
        'selection_rule': SELECTION, 'selected_nodes': {f'P{p}': dict(node=k, region=labels[k], thickness_mm=float(th[k]),
                                                                       percentile_thickness_mm=float(np.nanpercentile(th, p)))
                                                        for p, k in pick.items()},
        'n_complete_nodes': int(complete.sum()), 'covariates_on_curves': 'sex at sample proportion female '
        f'({pfem:.3f}); thickness from a linear fit on age at that node', 'centiles': CENTILES,
        'bandwidth_mm': v4z.BANDWIDTH}, indent=1))
    print(open(OUT / 'run_metadata.json').read())


if __name__ == '__main__':
    main()
