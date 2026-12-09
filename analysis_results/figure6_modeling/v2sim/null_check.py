"""V2 null tests on the full pipeline output (record of 2026-12-05: |simulated age slope| < 1e-8, both versions).

For each null condition (null_a_A, null_a_B, null_b_A, null_b_B) on the 4,517-node mask, with simulated samples set
missing wherever the observed profile is missing:
- pipeline check: max |MD_sim - D_GM| over all retained samples (both nulls should return D_GM exactly);
- R9 + A1 whole-cortex depth contrast C (original and shifted bands), models A and B: age slope per decade
  (depth_contrast_r9.contrast / design / beta_age, all 193 CN);
- PC1-3: node-mean score of simulated log MD on the observed young PCA-N basis, OLS age slope (all 193 CN);
- projection residual relative to the simulated young mean and the observed basis: age slope in older CN.
Writes outputs/v2_simulation/null_tests.json and null_tests.csv. Run from the repository root package path.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9, pca_n, task4, v4z  # noqa: E402
from common import OUT, cohort, git_hash, nodes, sha256  # noqa: E402

TOL = 1e-8
CONDS = ['null_a_A', 'null_a_B', 'null_b_A', 'null_b_B']


def load_sim(ids, stage, names):
    out = {n: np.empty((len(ids), 4687, 21)) for n in names}
    for i, s in enumerate(ids):
        with np.load(OUT / 'subjects' / s / f'{s}_{stage}.npz') as z:
            for n in names:
                out[n][i] = z[n]
    return out


def slope(y, x):
    return float(np.linalg.lstsq(x, y, rcond=None)[0][1])


def main():
    c = v4z.cohort(False)
    roster = cohort()
    assert np.array_equal(c['ids'], roster.subject_id.to_numpy()), 'v4z cohort order differs from frozen roster'
    keep = nodes().in_mask.to_numpy(bool)
    obs = task4.transform_profiles(c['y'], 'log')[:, keep]                    # log MD, 193 x 4517 x 21
    young = ~c['older']
    mu = pca_n.node_mean(obs[young])
    P, _ = pca_n.pca_basis(obs[young] - mu)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        thick = np.nanmean(c['thick'][:, keep], axis=1)
    frame = pd.DataFrame({'age_decade': c['age'] / 10, 'sex': c['sex'], 'thickness': thick, 'age': c['age']})
    sim = load_sim(c['ids'], 'null', CONDS)
    D = json.loads((OUT / 'tissue_diffusivities.json').read_text())['D_GM']
    rows = []
    for name in CONDS:
        x = sim[name][:, keep]
        x[~np.isfinite(obs)] = np.nan
        dev = float(np.nanmax(np.abs(x - D)))
        res = {'condition': name, 'max_abs_md_minus_D_GM': dev, 'n_missing_samples': int(np.isnan(x).sum() - np.isnan(obs).sum())}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for b, (oi, ii) in (('original', (r9.OUTER, r9.INNER)), ('shifted', (r9.OUTER_SHIFT, r9.INNER_SHIFT))):
                o, i, r = r9.contrast(x, oi, ii)
                f = frame.assign(C=(np.nanmean(o, 1) - np.nanmean(i, 1)) * r9.UNIT, R=np.nanmean(r, 1) * r9.UNIT)
                for m in ('A', 'B'):
                    res[f'R9_{m}_{b}'] = slope(f.C.to_numpy(), r9.design(f, m).to_numpy())
            lx = np.log(x)
            sc = np.nanmean(lx @ P, axis=1)                                # NaN profile -> NaN score
            xd = np.column_stack([np.ones(len(frame)), frame.age_decade - frame.age_decade.mean(),
                                  (frame.sex == 2).astype(float), frame.thickness - frame.thickness.mean()])
            for j in range(3):
                ok = np.isfinite(sc[:, j])
                res[f'PC{j + 1}_score'] = slope(sc[ok, j], xd[ok])
            res_o = pca_n.proj_residual(lx[~young], pca_n.node_mean(lx[young]), P)
            ro = np.nanmean(res_o.sum(-1), axis=1)
            res['proj_residual_older'] = slope(ro, np.column_stack([np.ones(len(ro)), c['age'][~young] / 10]))
        rows.append(res)
    t = pd.DataFrame(rows)
    slopes = [k for k in t.columns if k.startswith(('R9_', 'PC', 'proj_'))]
    t['max_abs_slope'] = t[slopes].abs().max(axis=1)
    t['passed'] = t.max_abs_slope < TOL
    t.to_csv(OUT / 'null_tests.csv', index=False)
    (OUT / 'null_tests.json').write_text(json.dumps({
        'tolerance': TOL, 'all_passed': bool(t.passed.all()), 'results': t.to_dict('records'),
        'git_hash': git_hash(), 'source_sha256': sha256(__file__)}, indent=1, default=float))
    print(t.T.to_string())


if __name__ == '__main__':
    main()
