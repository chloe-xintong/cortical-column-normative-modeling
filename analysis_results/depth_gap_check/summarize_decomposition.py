"""Summarize decomposition runs: ΔR² (column mean, full), gap = full − mean with paired subject bootstrap CI.

ΔR² and the bootstrap follow spatial_scale_unified/scripts/summarize.py main(): mean subject losses over
repeats, 10,000 common subject draws (seed 20261202), age variance recomputed per draw, percentile 95% CI.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AR = HERE.parent
CHANGE = {'G0': 'none (R6)', 'G1': '+ protocol covariate (P2 vs other)',
          'G2': 'round-2 list (196; D0343 sex coded 8 as in round 2)', 'G2b': 'add back D0271, D0285 (195, valid sex)',
          'G2c': 'add D0343 only (194; sex coded 8 as in round 2)', 'G3': 'round-2 alpha grid (1e-6..1e8, 29, fixed)', 'G5': 'round-2 splitter (unstratified KFold)',
          'G4': 'G1 + G2 + G3', 'G6': 'G1 + G2 + G3 + G5 (all round-2 settings)'}


def summarize(d):
    d = d.assign(se=(d.prediction - d.age) ** 2, base_se=(d.baseline_prediction - d.age) ** 2)
    assert d.groupby(['representation', 'subject_id']).repeat.nunique().eq(20).all()
    s = d.groupby(['subject_id', 'representation'])[['age', 'se', 'base_se']].mean()
    se = s.se.unstack()
    base = s.base_se.unstack()['R-col-full']
    age = s.age.unstack().loc[se.index, 'R-col-full'].to_numpy()
    n = len(age)
    idx = np.random.default_rng(20261202).integers(0, n, size=(10000, n))
    var, vboot = np.var(age), np.var(age[idx], axis=1)
    dr = {r: (base - se[r]).mean() / var for r in se}
    est = (se['R-col-mean'] - se['R-col-full']).mean() / var
    draws = (se['R-col-mean'].to_numpy()[idx].mean(1) - se['R-col-full'].to_numpy()[idx].mean(1)) / vboot
    return n, dr['R-col-mean'], dr['R-col-full'], est, *np.quantile(draws, [.025, .975])


def main():
    rows = []
    for run, change in CHANGE.items():
        files = sorted((HERE / 'oof' / run).glob('repeat_*.csv'))
        if len(files) != 20:
            print(run, 'incomplete', len(files)); continue
        n, m, f, g, lo, hi = summarize(pd.concat(map(pd.read_csv, files)))
        rows.append(dict(run=run, change=change, n_subjects=n, delta_r2_colmean=m, delta_r2_full=f, gap=g, gap_ci_low=lo, gap_ci_high=hi))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / 'decomposition.csv', index=False, float_format='%.6f')
    print(out.round(4).to_string(index=False))
    # Reference values recomputed from saved outputs with the same function.
    r6 = pd.read_csv(AR / 'validation_pre_nm/task3/summary/representations/all_oof_predictions.csv')
    r6 = r6[(r6.analysis == 'primary') & r6.representation.isin(['R-col-mean', 'R-col-full'])]
    r2 = pd.read_csv(AR / 'representation_step1/outputs/summary_expanded/all_oof_predictions.csv')
    r2 = r2[(r2.analysis == 'primary') & r2.representation.isin(['R-col-mean', 'R-col-full'])]
    for label, d in [('R6 saved', r6), ('round 2 saved', r2)]:
        print(label, np.round(summarize(d[['repeat', 'subject_id', 'age', 'representation', 'prediction', 'baseline_prediction']]), 6))


if __name__ == '__main__':
    main()
