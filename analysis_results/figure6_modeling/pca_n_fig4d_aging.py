"""Fig 4d (revised 2026-12-08): Z2 PC1 centile curves at three nodes chosen by aging effect. Display only, no new test.

Model: Z2 refitted to all 193 CN (as pca_n_fig4 / A8 run_a8_point; point estimate). Calibration is Fig 4c (OOF).
Selection: eligible nodes = usable PC1 and thickness in all 193 CN and in the R9 node mask (in_mask: not excluded label,
no thickness gap, no short-column fail). For the P10, P50 and P90 of the A8 PC1 T-equivalent Δ55→75 over all 4,687 nodes
(a8_node_delta_point.csv), take the eligible node with the closest Δ whose DK region is not already used (in P10, P50,
P90 order).
Curves: female, thickness fixed at the node's CN mean thickness; centiles 5/25/50/75/95 (predictive t, age-varying
variance). Points: PC1 adjusted to female and the node mean thickness, s_i - [m(x_i) - m(x_i with female, mean thickness)].
Run from repo root: python -m analysis_results.figure6_modeling.pca_n_fig4d_aging
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from analysis_results.figure6_modeling import pca_n, task4, task6, v4z

OUT = pca_n.ROOT / 'pca_n_fig4d_aging'
A8 = pca_n.ROOT.parents[1] / 'normative_pcan/aging_T/a8_node_delta_point.csv'
MASK = pca_n.ROOT / 'depth_contrast_r9/node_mask.csv'
CENTILES = (5, 25, 50, 75, 95)


def main():
    OUT.mkdir(exist_ok=True)
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')
    young = np.flatnonzero(~c['older'])
    mu = pca_n.node_mean(ly[young]); P, _ = pca_n.pca_basis(ly[young] - mu)
    S = ly @ P                                            # PC1 sign does not depend on the PC2 flip
    knots = v4z.spline_knots(c['age'])
    allr = np.arange(len(c['ids']))
    model = v4z.fit_candidate(S, v4z.design(c, allr, 'Z2', knots), c['age'], c['weights'], hetero=True, scale='raw')
    meta = task6.load(False)['metadata']
    labels = (meta['hemisphere'].astype(str) + ' ' + meta['dk_label_name'].astype(str)).to_numpy()
    mask = pd.read_csv(MASK).sort_values('node_index')
    assert np.array_equal(mask.hemisphere.to_numpy(), meta['hemisphere'].astype(str).to_numpy())
    a8 = pd.read_csv(A8).sort_values('node_position')
    assert len(a8) == S.shape[1] == len(mask)
    dT = a8.PC1_delta_T_equivalent.to_numpy()
    with np.errstate(invalid='ignore'):
        th = np.nanmean(c['thick'], 0)
    ok = (np.isfinite(S[..., 0]).all(0) & np.isfinite(c['thick']).all(0) & mask.in_mask.to_numpy()
          & np.isfinite(dT) & np.isin(meta['dk_label_name'].astype(str).to_numpy(), ['unknown', 'nan'], invert=True))

    pick, used = {}, set()
    for p in (10, 50, 90):
        target = float(np.nanpercentile(dT, p))
        for k in np.argsort(np.where(ok, np.abs(dT - target), np.inf)):
            if ok[k] and labels[k] not in used:
                pick[p] = dict(node=int(k), region=labels[k], target_T=target, delta_T=float(dT[k]),
                               delta_raw=float(a8.PC1_delta.iloc[k]), thickness_mm=float(th[k]))
                used.add(labels[k]); break

    grid = np.unique(np.r_[np.linspace(c['age'].min(), c['age'].max(), 101), 55., 75.])
    spl = v4z.natural_spline(grid, knots)
    xg = np.zeros((len(grid), S.shape[1], 5)); xg[..., 0] = 1; xg[..., 1:3] = spl[:, None]; xg[..., 3] = 1.
    xg[..., 4] = th[None]
    loc, scale2, df = task4.predict_depths(model['fit'], xg)
    scale2 = scale2 * np.exp(model['gamma'][None] * ((grid / 10)[:, None, None] - model['abar'][None]))
    xi = v4z.design(c, allr, 'Z2', knots)
    xr = xi.copy(); xr[..., 3] = 1.; xr[..., 4] = th[None]
    m_obs = task4.predict_depths(model['fit'], xi)[0]; m_ref = task4.predict_depths(model['fit'], xr)[0]
    rows, pts = [], []
    for p, d in pick.items():
        k = d['node']
        i55, i75 = np.searchsorted(grid, [55., 75.])
        d['curve_delta_raw'] = float(loc[i75, k, 0] - loc[i55, k, 0])
        assert abs(d['curve_delta_raw'] - d['delta_raw']) < 1e-8, d   # curve median change = A8 Δ (thickness fixed)
        dfk = df[k, 0] if np.ndim(df) else df
        for q in CENTILES:
            rows += [dict(percentile=p, node=k, region=d['region'], age=a, centile=q,
                          value=loc[i, k, 0] + student_t.ppf(q / 100, dfk) * np.sqrt(scale2[i, k, 0]))
                     for i, a in enumerate(grid)]
        adj = S[:, k, 0] - (m_obs[:, k, 0] - m_ref[:, k, 0])
        pts += [dict(percentile=p, node=k, region=d['region'], age=a, pc1_adjusted=v, pc1=s, older=o)
                for a, v, s, o in zip(c['age'], adj, S[:, k, 0], c['older'])]
    pd.DataFrame(rows).to_csv(OUT / 'centile_curves.csv', index=False)
    pd.DataFrame(pts).to_csv(OUT / 'centile_points.csv', index=False)
    (OUT / 'run_metadata.json').write_text(json.dumps({
        'purpose': 'Fig 4d display only; Z2 refitted to all 193 CN (point estimate); calibration in Fig 4c (OOF)',
        'selection_rule': __doc__.split('Selection: ')[1].split('\nCurves:')[0].replace('\n', ' '),
        'selected_nodes': {f'P{p}': d for p, d in pick.items()}, 'n_eligible_nodes': int(ok.sum()),
        'covariates_on_curves': 'female; thickness fixed at the node CN mean', 'centiles': CENTILES}, indent=1))
    print(open(OUT / 'run_metadata.json').read())


if __name__ == '__main__':
    main()
