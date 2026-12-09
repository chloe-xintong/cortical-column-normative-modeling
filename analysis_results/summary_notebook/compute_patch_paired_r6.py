"""2S-2: ico4 patch-mean vs references on R6 (N = 193). No refit; read-only on R6 outputs.

Inputs: validation_pre_nm/task3/summary/{patch,spatial}/subject_mean_losses.csv (log MD).
Bootstrap and test exactly as R6 summarize.py (stores_and_metrics / comparison): seed from
unified_config (20261202), 10,000 subject draws over sorted subject ids, age variance per draw,
difference = ΔR²(patch) − ΔR²(reference), one-sided superiority p = (1 + #{draw <= 0}) / 10001.
Check: patch − ico4 reproduces R6 supplementary_parcel_patch_vs_ico4_descriptive.csv.
R6 ran only the full patch profile (no patch column-mean / PCA-3), so only patch_full is compared.
Output: derived/S2S2_patch_paired_R6.csv. Descriptive, no Holm (as in the original exploratory analysis).
"""
from pathlib import Path

import numpy as np
import pandas as pd

AR = Path(__file__).resolve().parents[1]
S = AR / 'validation_pre_nm/task3/summary'
REFS = ['ico4', 'DK', 'Schaefer400', 'ico5', 'fsaverage']
SEED = 20261202


def main():
    d = pd.concat([pd.read_csv(S / 'patch/subject_mean_losses.csv'), pd.read_csv(S / 'spatial/subject_mean_losses.csv')])
    d = d[d['transform'].eq('log')]
    ref = pd.read_csv(S / 'supplementary_parcel_patch_vs_ico4_descriptive.csv')
    rows = []
    for analysis in ['primary', 'thickness_adjusted']:
        g = d[d.analysis.eq(analysis)]
        loss = g.pivot(index='subject_id', columns='representation', values='se').sort_index()
        base = g.pivot(index='subject_id', columns='representation', values='base_se').loc[loss.index]
        assert np.allclose(base['patch'], base['ico4']) and len(loss) == 193
        age = g[g.representation.eq('ico4')].set_index('subject_id').age.loc[loss.index].to_numpy()
        n = len(age)
        idx = np.random.default_rng(SEED).integers(0, n, size=(10000, n))
        v, vb = np.var(age), np.var(age[idx], axis=1)
        for r in REFS:
            est = (loss[r] - loss['patch']).mean() / v
            b = (loss[r].to_numpy()[idx].mean(1) - loss['patch'].to_numpy()[idx].mean(1)) / vb
            rows.append(dict(analysis=analysis, patch='patch_full', reference=r,
                             reference_kind='point-sampled full profile' if r.startswith(('ico', 'fs')) else 'parcel profile',
                             n_subjects=n, delta_r2_difference=est, ci_low=np.quantile(b, .025), ci_high=np.quantile(b, .975),
                             p_one_sided=(1 + np.count_nonzero(b <= 0)) / 10001, boot_se=np.std(b, ddof=1)))
        chk = ref[(ref.analysis == analysis) & (ref.representation == 'patch')].iloc[0]
        mine = [x for x in rows if x['analysis'] == analysis and x['reference'] == 'ico4'][0]
        assert np.allclose([mine['delta_r2_difference'], mine['ci_low'], mine['ci_high'], mine['p_one_sided']],
                           [chk.delta_r2_difference, chk.ci95_low, chk.ci95_high, chk.p_raw], atol=1e-12), analysis
    out = pd.DataFrame(rows)
    out.to_csv(AR / 'summary_notebook/derived/S2S2_patch_paired_R6.csv', index=False, float_format='%.15g')
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
