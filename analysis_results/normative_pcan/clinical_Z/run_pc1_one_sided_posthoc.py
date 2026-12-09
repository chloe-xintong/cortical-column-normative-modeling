"""Post-hoc PC1 one-sided burden at node and DK scales; effect sizes and CIs only."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
sys.path.insert(0, str(REPO))
from analysis_results.normative_pcan.clinical_Z import run_controls as rc
PLAN = 'PC1_ONE_SIDED_POSTHOC.md'


def burden(a, positive):
    valid = np.isfinite(a)
    assert np.all(valid.sum(axis=1) > 0)
    hit = a > 2 if positive else a < -2
    return (valid & hit).sum(axis=1) / valid.sum(axis=1)


def main():
    f = pd.read_csv(OUT / 'participant_table.csv', dtype={'subject_id': str})
    z = np.load(OUT / 'z2_pcan.npy', mmap_mode='r')[:, :, 0].astype(float)
    assert z.shape == (217, 4687) and len(f) == len(z)
    pos = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/task6_r7/z_layer/positions.csv')
    nodes = pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    assert len(nodes) == z.shape[1] and np.array_equal(nodes.node_position, np.arange(z.shape[1]))
    names = nodes.dk_label_name.astype(str)
    labels = (nodes.hemisphere.astype(str) + '_' + names).to_numpy(str)
    labels[names.isin(['unknown', 'corpuscallosum', 'nan', 'None', '']).to_numpy()] = ''
    regions = sorted(set(labels) - {''})
    assert len(regions) == 68
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        dk = np.column_stack([np.nanmean(z[:, labels == r], axis=1) for r in regions])
    cn = f.diagnosis_at_scan.eq('Normal').to_numpy()
    assert cn.sum() == 156 and f.cohort_G.sum() == 177 and f.cohort_C.sum() == 217
    def cn_standardize(a):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mean = np.nanmean(a[cn], axis=0)
            sd = np.nanstd(a[cn], axis=0, ddof=1)
        if not np.all(np.isfinite(sd) & (sd > 0)):
            raise RuntimeError('CN OOF scale contains a zero or missing SD')
        return (a - mean) / sd
    arrays = {'node_raw': z, 'dk_raw': dk,
              'node_cnstd': cn_standardize(z), 'dk_cnstd': cn_standardize(dk)}
    keys = []
    for scale, a in arrays.items():
        for suffix, positive in [('positive', True), ('negative', False)]:
            key = f'{scale}_{suffix}'
            f[key] = burden(a, positive)
            keys.append(key)
    assert np.allclose(f.node_raw_negative, f.pc1_negative, atol=1e-7, rtol=0)
    assert np.allclose(f.node_raw_positive + f.node_raw_negative, f.pc1_two_sided, atol=1e-7, rtol=0)
    f[['subject_id','diagnosis_at_scan','age_at_scan','cohort_G','cohort_C',*keys]].to_csv(
        OUT / 'pc1_one_sided_participant.csv', index=False)
    # AUC in cohort G, with a common set of diagnosis-stratified bootstrap rows.
    g = f.loc[f.cohort_G].reset_index(drop=True)
    dx = g.diagnosis_at_scan
    groups = [np.flatnonzero(dx.eq(x)) for x in ('Normal','MCI','AD')]
    assert list(map(len, groups)) == [156,15,6]
    def aucs(d):
        labs = d.diagnosis_at_scan
        return np.array([[rc.auc(d.loc[labs.eq(x), k].to_numpy(float),
                                 d.loc[labs.eq('Normal'), k].to_numpy(float))
                          for x in ('MCI','AD')] for k in keys])
    point = aucs(g)
    rng = np.random.default_rng(rc.SEED)
    boot = np.empty((rc.DRAWS, len(keys), 2), np.float32)
    for b in range(rc.DRAWS):
        ix = np.concatenate([rng.choice(group, len(group)) for group in groups])
        boot[b] = aucs(g.iloc[ix])
    rows = []
    for j, key in enumerate(keys):
        scale, direction = key.rsplit('_', 1)
        for k, contrast in enumerate(('MCI vs CN','AD vs CN')):
            low, high = np.percentile(boot[:,j,k], [2.5,97.5])
            rows.append(dict(scale=scale, direction=direction, contrast=contrast,
                             auc=float(point[j,k]), ci95_low=float(low), ci95_high=float(high),
                             n_cn=156, n_case=15 if k == 0 else 6, n_boot=rc.DRAWS,
                             status='post hoc exploratory'))
    pd.DataFrame(rows).to_csv(OUT / 'pc1_one_sided_auc.csv', index=False)
    # HC3 cognition associations in G (B8 comparison) and C (original R7-B P2 cohort).
    cog = []
    for key in keys:
        sd_cn = f.loc[cn, key].std(ddof=1)
        assert np.isfinite(sd_cn) and sd_cn > 0, key
        for cohort in ('G','C'):
            d = f.loc[f[f'cohort_{cohort}'] & f.global_cognition.notna()].copy()
            d['burden_cn_sd'] = (d[key] - f.loc[cn, key].mean()) / sd_cn
            fit = smf.ols(f'global_cognition ~ burden_cn_sd + {rc.COVS}', d).fit(cov_type='HC3')
            low, high = fit.conf_int().loc['burden_cn_sd']
            scale, direction = key.rsplit('_', 1)
            cog.append(dict(scale=scale, direction=direction, cohort=cohort, n=len(d),
                            beta_per_cn_sd=float(fit.params['burden_cn_sd']),
                            ci95_low=float(low), ci95_high=float(high),
                            cn_burden_sd=float(sd_cn), status='post hoc exploratory'))
    pd.DataFrame(cog).to_csv(OUT / 'pc1_one_sided_cognition.csv', index=False)
    desc = []
    for key in keys:
        scale, direction = key.rsplit('_', 1)
        for dx_name in ('Normal','MCI','AD'):
            values = g.loc[g.diagnosis_at_scan.eq(dx_name), key]
            desc.append(dict(scale=scale, direction=direction, diagnosis=dx_name, n=len(values),
                             median_fraction=float(values.median()),
                             zero_fraction=float((values == 0).mean())))
    pd.DataFrame(desc).to_csv(OUT / 'pc1_one_sided_descriptives.csv', index=False)
    (OUT / 'pc1_one_sided_metadata.json').write_text(json.dumps({
        'plan': PLAN, 'status': 'post hoc exploratory', 'source_z': 'z2_pcan.npy (PCA-N/Z2)',
        'n_subjects': len(f), 'n_nodes': z.shape[1], 'n_dk': len(regions),
        'bootstrap': {'draws': rc.DRAWS, 'seed': rc.SEED, 'strata': ['Normal','MCI','AD']},
        'cognition': 'OLS HC3; GCC per one older-CN SD burden; age, sex, coverage covariates',
        'inference': 'effect sizes and 95% CI only; no p values or FDR family'}, indent=2) + '\n')
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(cog).round(4).to_string(index=False))


if __name__ == '__main__': main()
