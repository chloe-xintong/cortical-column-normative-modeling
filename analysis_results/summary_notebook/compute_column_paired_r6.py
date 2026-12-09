"""3D: column-level paired comparisons on R6 (N = 193). No refit; read-only on saved OOF predictions.

Inputs: validation_pre_nm/task3/summary/representations/subject_mean_losses.csv (col-mean, col-full, col-pca-3)
and depth_series/oof_six_depths (col-pts-6) + oof_depth_counts/pts{3,5,11} (same R6 cohort/folds/preprocessing/alpha rule).
Depth-count series 21 -> 11 -> 6 -> 5 -> 3: each k-depth − 21 (non-inferiority p, margin −0.01, and two-sided p).
Also writes derived/S3D_column_metrics_R6.csv (marginal ΔR² and 95% CI per representation).
Bootstrap as R6 summarize.py / depth_series/figures/make_depth_figures.py: losses averaged over 20 repeats,
10,000 subject draws (seed 20261202) over sorted subject ids, age variance per draw.
Difference = ΔR²(representation) − ΔR²(col-full) for 6 depths and PCA-3, ΔR²(col-full) − ΔR²(col-mean) for the mean.
  - p_two_sided: centered bootstrap p, (1 + #{|b − est| >= |est|}) / 10001 (as in the depth figure)
  - p_noninferiority: margin −0.01, (1 + #{b <= −0.01}) / 10001 (R6 comparison(), test='noninferiority')
Checks: full − mean reproduces depth_series_paired.csv (p 0.0073) and R6's exploratory file; PCA-3 − full
reproduces original_Holm38_comparisons.csv. All rows here are descriptive (no Holm).
Output: derived/S3D_column_paired_R6.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

AR = Path(__file__).resolve().parents[1]
S = AR / 'validation_pre_nm/task3/summary'
MARGIN = -.01
PTS = [3, 5, 6, 11]                                  # depth counts below 21 (21 = R-col-full)
REPS = ['R-col-mean'] + [f'R-col-pts-{k}' for k in PTS] + ['R-col-full', 'R-col-pca-3']


def main():
    los = pd.read_csv(S / 'representations/subject_mean_losses.csv')
    los = los[los['transform'].eq('log')]
    files = [AR / f'depth_series/oof_six_depths/repeat_{i:02d}.csv' for i in range(20)]
    files += [AR / f'depth_series/oof_depth_counts/pts{k}/repeat_{i:02d}.csv' for k in PTS if k != 6 for i in range(20)]
    six = pd.concat([pd.read_csv(f) for f in files])
    six = six.assign(se=(six.prediction - six.age) ** 2, base_se=(six.baseline_prediction - six.age) ** 2)
    assert six.groupby(['analysis', 'subject_id']).repeat.nunique().eq(20).all()
    six = six.groupby(['analysis', 'subject_id', 'representation'])[['age', 'se', 'base_se']].mean().reset_index()
    h38 = pd.read_csv(S / 'representations/original_Holm38_comparisons.csv')
    exl = pd.read_csv(S / 'exploratory_full_PCA3_minus_column_mean.csv')
    dsp = pd.read_csv(AR / 'depth_series/figures/depth_series_paired.csv')
    rows, metrics = [], []
    for a in ['primary', 'thickness_adjusted']:
        g = pd.concat([los[los.analysis.eq(a)], six[six.analysis.eq(a)]])
        loss = g.pivot(index='subject_id', columns='representation', values='se').sort_index()
        base = g.pivot(index='subject_id', columns='representation', values='base_se').loc[loss.index]
        assert len(loss) == 193 and np.allclose(base['R-col-pts-6'], base['R-col-full'])
        age = g[g.representation.eq('R-col-full')].set_index('subject_id').age.loc[loss.index].to_numpy()
        idx = np.random.default_rng(20261202).integers(0, len(age), size=(10000, len(age)))
        v, vb = np.var(age), np.var(age[idx], axis=1)
        boot = {k: loss[k].to_numpy()[idx].mean(1) for k in REPS}
        bb = base['R-col-full'].to_numpy()
        for rep in REPS:                                                   # marginal ΔR² and CI (same bootstrap)
            assert np.allclose(base[rep], bb)
            d = (bb[idx].mean(1) - boot[rep]) / vb
            metrics.append(dict(analysis=a, representation=rep, delta_r2=(bb - loss[rep]).mean() / v,
                                ci_low=np.quantile(d, .025), ci_high=np.quantile(d, .975)))
        pairs = [('R-col-full', 'R-col-mean')] + [(f'R-col-pts-{k}', 'R-col-full') for k in PTS] + [('R-col-pca-3', 'R-col-full')]
        for rep, ref in pairs:
            est = (loss[ref] - loss[rep]).mean() / v
            b = (boot[ref] - boot[rep]) / vb
            rows.append(dict(analysis=a, representation=rep, reference=ref, delta_r2_difference=est,
                             ci_low=np.quantile(b, .025), ci_high=np.quantile(b, .975),
                             ci90_low=np.quantile(b, .05), ci90_high=np.quantile(b, .95),
                             p_two_sided=(1 + np.count_nonzero(abs(b - est) >= abs(est))) / 10001,
                             p_noninferiority=(1 + np.count_nonzero(b <= MARGIN)) / 10001,
                             family='descriptive (not in preregistered 38-test family; no Holm)'))
        out = {(r['representation'], r['reference']): r for r in rows if r['analysis'] == a}
        r, ref = out[('R-col-full', 'R-col-mean')], dsp[(dsp.version == a) & (dsp.representation == 'col-mean')].iloc[0]
        assert np.allclose([r['delta_r2_difference'], r['p_two_sided']], [-ref['diff'], ref.p], atol=1e-12), a
        e = exl[(exl.cohort == 'main') & (exl.analysis == a) & (exl.representation == 'R-col-full')].iloc[0]
        assert np.allclose([r['ci_low'], r['ci_high']], [e.ci95_low, e.ci95_high], atol=1e-12), a
        r, h = out[('R-col-pca-3', 'R-col-full')], h38[(h38.analysis == a) & (h38.representation == 'R-col-pca-3') & (h38.reference == 'R-col-full')].iloc[0]
        assert np.allclose([r['delta_r2_difference'], r['ci_low'], r['ci_high'], r['p_noninferiority']],
                           [h.delta_r2_difference, h.ci95_low, h.ci95_high, h.p_raw], atol=1e-12), a
        out[('R-col-pca-3', 'R-col-full')]['p_holm_38'] = h.p_holm_38
        out[('R-col-pca-3', 'R-col-full')]['family'] = 'preregistered 38-test family (non-inferiority, Holm)'
    t = pd.DataFrame(rows)
    t.loc[t.representation.eq('R-col-full'), 'p_noninferiority'] = np.nan   # not a non-inferiority question
    t.to_csv(AR / 'summary_notebook/derived/S3D_column_paired_R6.csv', index=False, float_format='%.15g')
    m = pd.DataFrame(metrics)
    m.to_csv(AR / 'summary_notebook/derived/S3D_column_metrics_R6.csv', index=False, float_format='%.15g')
    print(m.round(4).to_string(index=False))
    print(t.drop(columns='family').round(4).to_string(index=False))


if __name__ == '__main__':
    main()
