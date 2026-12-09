"""Exploratory paired ΔR²: R-col-full − R-col-mean (depth gain at the column level).

Not part of the 38-test Holm family. Uses the same fixed OOF predictions, subject-level
loss averaging, bootstrap seed (20261202) and 10,000 subject resamples as
summarize_mixed_depth_paired.py, and first reproduces an existing family comparison
(R-col-mean − R-reg-mean) as a check. Output: outputs/summary_mixed_depth_paired_exploratory/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [('R-col-full', 'R-col-mean')]


def main():
    full = pd.read_csv(ROOT / 'outputs/summary_expanded/all_oof_predictions.csv')
    full['se'] = (full.prediction - full.age) ** 2
    samples = np.random.default_rng(20261202).integers(0, 196, size=(10000, 196))
    family = pd.read_csv(ROOT / 'outputs/summary_mixed_depth_paired/paired_delta_r2_comparisons.csv')
    rows = []
    for analysis in ['primary', 'thickness_adjusted']:
        d = full[full.analysis.eq(analysis)]
        subject = d.groupby(['subject_id', 'representation'])[['age', 'se']].mean()
        se = subject.se.unstack('representation')
        age = subject.age.unstack('representation').loc[se.index, 'R-reg-mean'].to_numpy()
        assert len(age) == 196
        variance, vboot = np.var(age), np.var(age[samples], axis=1)
        boot = {n: se[n].to_numpy()[samples].mean(axis=1) for n in se.columns}

        def paired(x, ref):
            est = (se[ref] - se[x]).mean() / variance
            draws = (boot[ref] - boot[x]) / vboot
            return est, np.quantile(draws, .025), np.quantile(draws, .975), (1 + np.count_nonzero(draws <= 0)) / (len(draws) + 1)

        chk = family[(family.analysis == analysis) & (family.representation == 'R-col-mean') & (family.reference == 'R-reg-mean')].iloc[0]
        e, lo, hi, _ = paired('R-col-mean', 'R-reg-mean')
        assert np.allclose([e, lo, hi], [chk.delta_r2_difference, chk.ci_low, chk.ci_high], atol=1e-12), 'family check failed'
        for x, ref in PAIRS:
            e, lo, hi, p = paired(x, ref)
            rows.append(dict(analysis=analysis, representation=x, reference=ref, test='exploratory_superiority',
                             delta_r2_difference=e, ci_low=lo, ci_high=hi, p_bootstrap_uncorrected=p,
                             in_holm_family=False))
    out = ROOT / 'outputs/summary_mixed_depth_paired_exploratory'
    out.mkdir(exist_ok=True)
    res = pd.DataFrame(rows)
    # Holm across the two analyses of this exploratory comparison only (not the 38-test family).
    from statsmodels.stats.multitest import multipletests
    res['p_holm_2'] = multipletests(res.p_bootstrap_uncorrected, method='holm')[1]
    res.to_csv(out / 'paired_delta_r2_exploratory.csv', index=False)
    (out / 'run_metadata.json').write_text(json.dumps(dict(
        bootstrap_seed=20261202, bootstrap_repetitions=10000, unit='subject', retraining=False,
        family_check='R-col-mean − R-reg-mean reproduced to 1e-12', holm_family=False, holm_exploratory='Holm over the 2 analyses (primary, thickness_adjusted)',
        status='exploratory; Holm over 2 analyses (p_holm_2)'), indent=2) + '\n')
    print(res.to_string(index=False))


if __name__ == '__main__':
    main()
