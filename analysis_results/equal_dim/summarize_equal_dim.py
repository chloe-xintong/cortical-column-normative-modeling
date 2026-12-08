"""Summarize the equal-dimension (K = 50) analysis next to the original (unreduced) R6 results.

ΔR² and bootstrap as R6 (losses averaged over 20 repeats, 10,000 participant draws, seed 20261202, age variance per
draw). Paired differences, two-sided centred bootstrap p (descriptive, no correction):
  spatial: ico3, ico5, fsaverage, DK, Schaefer100/200/400 − ico4;  depth: column mean, 6 depths − 21 depths (= ico4).
Original values: same comparisons on the unreduced R6 / depth-series OOF predictions.
Outputs: equal_dim_metrics.csv, equal_dim_paired.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AR = HERE.parent
REPS = ['DK', 'Schaefer100', 'Schaefer200', 'Schaefer400', 'ico3', 'ico4', 'ico5', 'fsaverage', 'col-mean', 'col-pts-6',
        'reg-mean']
PAIRS = [(r, 'ico4') for r in ['ico3', 'ico5', 'fsaverage', 'DK', 'Schaefer100', 'Schaefer200', 'Schaefer400', 'col-mean', 'col-pts-6',
                               'reg-mean']] + [('col-mean', 'reg-mean')]   # reg-mean pairs added post hoc 2026-12-08


def losses(d):
    d = d.assign(se=(d.prediction - d.age) ** 2, base_se=(d.baseline_prediction - d.age) ** 2)
    assert d.groupby(['analysis', 'representation', 'subject_id']).repeat.nunique().eq(20).all()
    return d.groupby(['analysis', 'subject_id', 'representation'])[['age', 'se', 'base_se']].mean().reset_index()


def original():
    sp = pd.read_csv(AR / 'validation_pre_nm/task3/summary/spatial/subject_mean_losses.csv')
    sp = sp[sp['transform'].eq('log') & sp.representation.isin(REPS)]
    rp = pd.read_csv(AR / 'validation_pre_nm/task3/summary/representations/subject_mean_losses.csv')
    rp = rp[rp['transform'].eq('log') & rp.representation.isin(['R-col-mean', 'R-reg-mean'])]
    rp = rp.assign(representation=rp.representation.map({'R-col-mean': 'col-mean', 'R-reg-mean': 'reg-mean'}))
    six = losses(pd.concat([pd.read_csv(AR / f'depth_series/oof_six_depths/repeat_{i:02d}.csv') for i in range(20)])
                 ).assign(representation='col-pts-6')
    return pd.concat([sp, rp, six])[['analysis', 'subject_id', 'representation', 'age', 'se', 'base_se']]


def summarize(L, version):
    met, pair = [], []
    for a in ['primary', 'thickness_adjusted']:
        g = L[L.analysis.eq(a)]
        se = g.pivot(index='subject_id', columns='representation', values='se').sort_index()
        base = g.pivot(index='subject_id', columns='representation', values='base_se').loc[se.index]
        bb = base['ico4'].to_numpy()
        assert all(np.allclose(base[r], bb) for r in REPS)
        age = g[g.representation.eq('ico4')].set_index('subject_id').age.loc[se.index].to_numpy()
        idx = np.random.default_rng(20261202).integers(0, len(age), size=(10000, len(age)))
        v, vb = np.var(age), np.var(age[idx], axis=1)
        boot = {r: se[r].to_numpy()[idx].mean(1) for r in REPS}
        for r in REPS:
            d = (bb[idx].mean(1) - boot[r]) / vb
            met.append(dict(version=version, analysis=a, representation=r, delta_r2=(bb - se[r]).mean() / v,
                            ci_low=np.quantile(d, .025), ci_high=np.quantile(d, .975)))
        for r, ref in PAIRS:
            est = (se[ref] - se[r]).mean() / v
            b = (boot[ref] - boot[r]) / vb
            pair.append(dict(version=version, analysis=a, representation=r, reference=ref, difference=est,
                             ci_low=np.quantile(b, .025), ci_high=np.quantile(b, .975),
                             p_two_sided=(1 + np.count_nonzero(abs(b - est) >= abs(est))) / 10001))
    return met, pair


def main():
    eq = losses(pd.concat([pd.read_csv(f) for r in REPS for f in sorted((HERE / 'oof' / r).glob('repeat_*.csv'))]))
    m1, p1 = summarize(eq, 'equal_dim_K50')
    m0, p0 = summarize(original(), 'original')
    m, p = pd.DataFrame(m0 + m1), pd.DataFrame(p0 + p1)
    m.to_csv(HERE / 'equal_dim_metrics.csv', index=False, float_format='%.15g')
    p.to_csv(HERE / 'equal_dim_paired.csv', index=False, float_format='%.15g')
    print(m.pivot_table(index=['analysis', 'representation'], columns='version', values='delta_r2').round(4).to_string())
    print(p.pivot_table(index=['analysis', 'representation'], columns='version', values=['difference', 'p_two_sided']).round(4).to_string())


if __name__ == '__main__':
    main()
