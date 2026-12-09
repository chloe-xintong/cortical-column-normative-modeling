"""S3-8 summary (PLAN.md sections 1, 4-6 as revised by section 7).

Metrics and bootstrap: R6 summarize.stores_and_metrics / comparison unchanged (participant bootstrap, 10,000 draws,
config seed; the same resample indices for every representation, so differences are paired).
Family R1-I2: one-sided superiority p, Holm over the six. Judgement per section 5 (main + k = 50).
Outputs: baseline_comparison.csv, baseline_contrasts.csv, FigS_baseline_methods.pdf/png, RESULTS.md.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'validation_pre_nm/task3/scripts'))
from pre_common import CFG  # noqa: E402
import summarize as r6s  # noqa: E402
from run_baseline import REPS  # noqa: E402

LABEL = {'B1a': 'DK thickness', 'B1b': 'Node thickness', 'B2a': 'DK mean MD (column)', 'B2b': 'DK mean MD (volumetric)',
         'B3a': 'vol2surf 0.5, nodes', 'B3b': 'vol2surf 0.5, DK mean', 'B4': 'vol2surf 21-depth profile',
         'B5': 'DK thickness + volumetric MD', 'B6': 'DK profile (column)', 'B7': 'DK thickness + DK profile',
         'O1': 'Column profile', 'O2': 'Column profile PCA-3', 'O3': 'Node thickness + column profile'}
LAYER = {r: 'node' for r in ('B1b', 'B3a', 'B4', 'O1', 'O2', 'O3')}
FAMILY = [('R1', 'B6', 'B2b'), ('R2', 'B6', 'B1a'), ('N1', 'O1', 'B3a'), ('N2', 'O1', 'B1b'),
          ('I1', 'B7', 'B1a'), ('I2', 'O3', 'B1b')]
DESCRIPTIVE = [('D1', 'O1', 'B4'), ('D2', 'B2a', 'B2b'), ('D3', 'B5', 'B1a'), ('D4', 'B6', 'B3b')]


def load():
    d = pd.concat([pd.read_csv(HERE / f'oof/{r}/repeat_{k:02d}.csv') for r in REPS for k in range(20)], ignore_index=True)
    assert d.groupby(['representation', 'version', 'subject_id']).repeat.nunique().eq(20).all()
    assert d.groupby(['repeat', 'subject_id']).baseline_prediction.nunique().eq(1).all()
    d['representation'] = d.representation + '|' + d.version
    d['transform'] = 'log'
    d['se'] = (d.prediction - d.age) ** 2
    d['base_se'] = (d.baseline_prediction - d.age) ** 2
    d['ae'] = (d.prediction - d.age).abs()
    return d


def judge(r):
    if r.p_holm >= .05:
        return 'No detectable difference'
    if r.ci95_low <= 0:
        return 'Holm p < 0.05 but 95% CI includes 0 (fits no rule)'
    if np.isnan(r.k50_diff):
        return 'k = 50 not available'
    if r.k50_diff < 0:
        return 'Difference may come from dimension or estimation efficiency'
    return 'More information' if r.k50_ci95_low > 0 else 'Better in main analysis, same direction at equal dimension'


def main():
    assert CFG['inference']['bootstrap_seed'] == 20261202
    d = load()
    stores, metrics = r6s.stores_and_metrics(d, HERE)
    store = stores[('primary', 'log')]
    m = metrics.assign(rep=metrics.representation.str.split('|').str[0], version=metrics.representation.str.split('|').str[1])
    n_feat = {r: int(np.prod(np.shape(__import__('run_baseline').features(r, __import__('pre_common').cohort())[0])))
              for r in REPS}
    n_feat['O2'] = 4687 * 3                                       # PCA-3 scores, not the 21-depth input
    wide = m.pivot(index='rep', columns='version', values=['delta_r2', 'ci95_low', 'ci95_high', 'fraction_alpha_final_boundary'])
    wide.columns = [f'{v}_{k}' for k, v in wide.columns]
    comp = wide.reset_index().assign(label=lambda x: x.rep.map(LABEL), layer=lambda x: x.rep.map(LAYER).fillna('region'),
                                     n_features=lambda x: x.rep.map(n_feat))
    comp.sort_values(['layer', 'main_delta_r2'], ascending=[False, False]).to_csv(HERE / 'baseline_comparison.csv', index=False)

    rows = []
    for fam, items in (('family', FAMILY), ('descriptive', DESCRIPTIVE)):
        for cid, a, b in items:
            test = 'superiority' if fam == 'family' else 'two_sided_difference'
            r = dict(id=cid, set=fam, a=a, b=b, a_label=LABEL[a], b_label=LABEL[b], layer=LAYER.get(a, 'region'),
                     **{k: v for k, v in r6s.comparison(store, f'{a}|main', f'{b}|main', test).items()
                        if k not in ('representation', 'reference', 'margin')})
            assert LAYER.get(a, 'region') == LAYER.get(b, 'region')       # no cross-layer contrast
            if f'{a}|k50' in store[0] and f'{b}|k50' in store[0]:
                k = r6s.comparison(store, f'{a}|k50', f'{b}|k50', test)
                r.update(k50_diff=k['delta_r2_difference'], k50_ci95_low=k['ci95_low'], k50_ci95_high=k['ci95_high'])
            else:
                r.update(k50_diff=np.nan, k50_ci95_low=np.nan, k50_ci95_high=np.nan)
            k20 = r6s.comparison(store, f'{a}|k20', f'{b}|k20', test) if f'{a}|k20' in store[0] and f'{b}|k20' in store[0] else None
            r.update(k20_diff=k20['delta_r2_difference'] if k20 else np.nan)
            rows.append(r)
    con = pd.DataFrame(rows).rename(columns={'delta_r2_difference': 'diff'})
    fam = con.set.eq('family')
    con['p_holm'] = np.nan
    con.loc[fam, 'p_holm'] = multipletests(con.loc[fam, 'p_raw'], method='holm')[1]
    con['judgement'] = [judge(r) if r.set == 'family' else 'descriptive' for r in con.itertuples()]
    con.to_csv(HERE / 'baseline_contrasts.csv', index=False)

    # figure: region and node panels, ordered by main ΔR²; k = 50 open markers beside
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[7, 6]))
    for ax, layer in zip(axes, ('region', 'node')):
        g = comp[comp.layer.eq(layer)].sort_values('main_delta_r2')
        y = np.arange(len(g))
        ax.errorbar(g.main_delta_r2, y + .12, xerr=[g.main_delta_r2 - g.main_ci95_low, g.main_ci95_high - g.main_delta_r2],
                    fmt='o', ms=3.5, color='#0072B2', lw=.8, capsize=0, label='Main')
        ax.errorbar(g.k50_delta_r2, y - .12, xerr=[g.k50_delta_r2 - g.k50_ci95_low, g.k50_ci95_high - g.k50_delta_r2],
                    fmt='o', ms=3.5, mfc='white', color='#0072B2', lw=.8, capsize=0, label='k = 50')
        ax.set_yticks(y, g.label, fontsize=7)
        ax.axvline(0, color='#999999', ls='--', lw=.6)
        ax.set_title('Region layer (DK 68)' if layer == 'region' else 'Node layer (ico4)', fontsize=8, loc='left')
        ax.set_xlabel('ΔR² (age)', fontsize=8)
        ax.tick_params(axis='x', labelsize=7)
    axes[1].legend(fontsize=6, frameon=False, loc='lower right')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'FigS_baseline_methods.{ext}', dpi=300)

    lines = ['# S3-8 baseline-method comparison: results', '',
             'Record: `PLAN.md` (642d6f4; revision 1, section 7, 4d0fb9f). Estimator: original R6 rule (S3-6 Not sensitive).',
             'Reuse checks (O1, O2, B2a, B6, B4 vs stored OOF): max |prediction difference| < 1e-12 in all 20 repeats.', '',
             '## Family R1–I2 (one-sided superiority, Holm over six)', '',
             '| ID | Comparison | ΔR² diff [95% CI] | Holm p | k = 50 diff [95% CI] | Judgement |', '|---|---|---|---|---|---|']
    for r in con[fam].itertuples():
        lines.append(f'| {r.id} | {r.a_label} − {r.b_label} | {r.diff:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] | '
                     f'{r.p_holm:.4f} | {r.k50_diff:+.3f} [{r.k50_ci95_low:+.3f}, {r.k50_ci95_high:+.3f}] | {r.judgement} |')
    lines += ['', '## Descriptive (two-sided bootstrap p, not in the family)', '',
              '| ID | Comparison | ΔR² diff [95% CI] | p | k = 50 diff |', '|---|---|---|---|---|']
    for r in con[~fam].itertuples():
        lines.append(f'| {r.id} | {r.a_label} − {r.b_label} | {r.diff:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] | '
                     f'{r.p_raw:.4f} | {r.k50_diff:+.3f} |')
    lines += ['', '## Representations (ΔR² main / k = 50 / k = 20)', '',
              '| Layer | Representation | Features | Main [95% CI] | k = 50 | k = 20 | α at boundary (main) |', '|---|---|---|---|---|---|---|']
    for r in comp.sort_values(['layer', 'main_delta_r2'], ascending=[False, False]).itertuples():
        lines.append(f'| {r.layer} | {r.rep} {r.label} | {r.n_features} | {r.main_delta_r2:.3f} [{r.main_ci95_low:.3f}, {r.main_ci95_high:.3f}] | '
                     f'{r.k50_delta_r2:.3f} | {r.k20_delta_r2:.3f} | {r.main_fraction_alpha_final_boundary:.2f} |')
    lines += ['', 'Files: `baseline_comparison.csv`, `baseline_contrasts.csv`, `subject_mean_losses.csv`, '
              '`representation_metrics.csv`, `FigS_baseline_methods.pdf/png`.']
    (HERE / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
