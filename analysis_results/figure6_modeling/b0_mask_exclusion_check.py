"""Descriptive check: R9 depth contrast (models A/B) and A8 whole-cortex Δ(55→75) without the six participants whose
DWI b0 brain mask includes much non-brain tissue (V2_AMENDMENT_2026-12-06c list). No preprocessing is rerun.

R9: refit from the saved participant values (outputs/depth_contrast_r9/participant_values.csv) with
depth_contrast_r9.frames / fit_all / bootstrap (10,000 draws, seed 1969); full-sample refit must reproduce
whole_cortex_fits.csv. A8: refit of normative_pcan/aging_T/run_a8_teq_point.py (Z2 mean model, young basis with PC2
flip, T-equivalent with young mean/SD) on the subsample; full-sample refit must reproduce
a8_whole_cortex_trajectory_Teq_point.csv. Output: outputs/b0_mask_exclusion_check/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9, pca_n, task4, v4z  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design  # noqa: E402

DROP = ['D0360', 'D0113', 'D0236', 'D0417', 'D0228', 'D0100']
OUT = REPO / 'analysis_results/figure6_modeling/outputs/b0_mask_exclusion_check'
A8 = REPO / 'analysis_results/normative_pcan/aging_T'


def r9_fit(people):
    vals = {b: tuple(people[f'{k}_{b}'].to_numpy() for k in ('outer', 'inner', 'ribbon')) for b in ('original', 'shifted')}
    fr = r9.frames(people.reset_index(drop=True), vals)
    point, _ = r9.fit_all(fr)
    boot = r9.bootstrap(fr, r9.DRAWS, r9.SEED)
    for i, r in point.iterrows():
        s = boot[f'{r.model}_{r.boundary}']
        point.loc[i, ['boot_ci_low', 'boot_ci_high']] = s.quantile([.025, .975]).to_numpy()
    return point


def a8_delta(c):
    ly = task4.transform_profiles(c['y'], 'log')
    young = ~c['older']
    mu = pca_n.node_mean(ly[young])
    P, _ = pca_n.pca_basis(ly[young] - mu)
    assert P[:7, 1].mean() < P[14:, 1].mean()
    P[:, 1] *= -1
    scores = ly @ P
    knots = v4z.spline_knots(c['age'])
    model = v4z.fit_candidate(scores, v4z.design(c, np.arange(len(c['ids'])), 'Z2', knots), c['age'], c['weights'],
                              hetero=True, scale='raw')
    with np.errstate(invalid='ignore'):
        thick = np.nanmean(c['thick'], axis=0)
        sd, m = np.nanstd(scores[young], axis=0, ddof=1), np.nanmean(scores[young], axis=0)
    grid = np.unique(np.r_[np.linspace(c['age'].min(), c['age'].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(model['fit'], fixed_design(grid, thick, knots))
    with np.errstate(invalid='ignore'):
        teq = np.nanmean((means - m[None]) / sd[None], axis=1)
    raw = np.nanmean(means, axis=1)
    i55, i75 = int(np.flatnonzero(grid == 55)[0]), int(np.flatnonzero(grid == 75)[0])
    return grid, teq, raw, teq[i75] - teq[i55], raw[i75] - raw[i55]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pv = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/depth_contrast_r9/participant_values.csv', dtype={'subject_id': str})
    assert set(DROP) <= set(pv.subject_id)
    full = r9_fit(pv)
    saved = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/depth_contrast_r9/whole_cortex_fits.csv')
    assert np.allclose(full.beta, saved.beta, rtol=1e-10) and np.allclose(full.se, saved.se, rtol=1e-8)
    sub = r9_fit(pv[~pv.subject_id.isin(DROP)])
    r = full[['model', 'boundary', 'beta', 'ci_low', 'ci_high', 'n']].merge(
        sub[['model', 'boundary', 'beta', 'ci_low', 'ci_high', 'n']], on=['model', 'boundary'], suffixes=('_full', '_excl6'))
    r['difference'] = r.beta_excl6 - r.beta_full
    r['pct_change'] = 100 * r.difference / r.beta_full
    r.to_csv(OUT / 'r9_whole_cortex_excl6.csv', index=False)

    c = v4z.cohort(False)
    grid, teq, raw, dt, dr = a8_delta(c)
    ref = pd.read_csv(A8 / 'a8_whole_cortex_trajectory_Teq_point.csv')
    assert np.allclose(ref[['PC1', 'PC2', 'PC3']], teq, rtol=1e-6, atol=1e-8), 'A8 refit does not reproduce saved Teq'
    keep = ~np.isin(c['ids'], DROP)
    cs = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in c.items()}
    _, _, _, dt6, dr6 = a8_delta(cs)
    a = pd.DataFrame({'pc': ['PC1', 'PC2', 'PC3'], 'delta_teq_full': dt, 'delta_teq_excl6': dt6,
                      'delta_score_full': dr, 'delta_score_excl6': dr6})
    a['teq_difference'] = a.delta_teq_excl6 - a.delta_teq_full
    a['teq_pct_change'] = 100 * a.teq_difference / a.delta_teq_full
    a.to_csv(OUT / 'a8_whole_cortex_delta_55_75_excl6.csv', index=False)
    groups = pv.set_index('subject_id').loc[DROP, ['group', 'age']].reset_index()
    (OUT / 'run_metadata.json').write_text(json.dumps({'dropped': groups.to_dict('records'), 'n_full': int(len(pv)),
        'n_excl6': int(keep.sum()), 'r9_bootstrap': {'draws': r9.DRAWS, 'seed': r9.SEED},
        'reproduced': ['whole_cortex_fits.csv', 'a8_whole_cortex_trajectory_Teq_point.csv']}, indent=1))
    print(groups.to_string()); print(r.round(5).to_string()); print(a.round(4).to_string())


if __name__ == '__main__':
    main()
