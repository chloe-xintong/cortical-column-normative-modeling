"""S3-6 summary (PLAN.md sections 3-5). Uses R6 summarize.py functions (stores_and_metrics, comparison,
representation_family) and a verbatim copy of its Holm32 block. Original-estimator families are recomputed from the
reproduced OOF and checked against the stored R6 files before use.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
AR = HERE.parent
sys.path.insert(0, str(AR / 'validation_pre_nm/task3/scripts'))
from pre_common import ROOT, SCALES  # noqa: E402
from summarize import ANALYSES, comparison, representation_family, stores_and_metrics  # noqa: E402

EST = ['original', 'extended', 'pinv']
S = ROOT / 'summary'


def load(stage):
    files = sorted((HERE / 'oof' / stage).glob('*/*/repeat_*.csv'))
    n_exp = {'representations': 20, 'spatial': 320, 'patch': 20}[stage]
    assert len(files) == n_exp, (stage, len(files))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert d.check_alpha_equal.all() and d.check_pred_absdiff.max() < 1e-5, stage
    frames = []
    for e in EST:
        frames.append(pd.DataFrame(dict(
            analysis=d.analysis, transform=d['transform'], repeat=d.repeat, outer_fold=d.outer_fold, subject_id=d.subject_id,
            age=d.age, representation=d.representation + '|' + e, prediction=d[f'prediction_{e}'],
            baseline_prediction=d.baseline_prediction, variance_gate_passed=d.variance_gate_passed,
            alpha_at_final_boundary=d.extended_at_new_bound if e == 'extended' else False)))
    x = pd.concat(frames, ignore_index=True)
    x['se'] = (x.prediction - x.age) ** 2; x['base_se'] = (x.baseline_prediction - x.age) ** 2; x['ae'] = abs(x.prediction - x.age)
    return d, x


def substore(store, est):
    loss, boot, v, vb = store
    cols = [c for c in loss if c.endswith('|' + est)]
    ren = {c: c.split('|')[0] for c in cols}
    return loss[cols].rename(columns=ren), {ren[c]: boot[c] for c in cols}, v, vb


def submetrics(m, est):
    m = m[m.representation.str.endswith('|' + est)].copy()
    m['representation'] = m.representation.str.split('|').str[0]
    return m


def holm32(ss):
    """Verbatim from summarize.py main(), Holm32 block."""
    spatial = []
    for trans in ['log', 'raw']:
        for analysis in ANALYSES:
            store = ss[(analysis, trans)]
            for name in SCALES:
                if name == 'ico4': continue
                spatial.append(dict(analysis=analysis, transform=trans, **comparison(store, name, 'ico4', 'two_sided_difference')))
                if name == 'ico5': spatial.append(dict(analysis=analysis, transform=trans, **comparison(store, name, 'ico4', 'equivalence')))
    sf = pd.DataFrame(spatial); assert len(sf) == 32
    sf['p_holm_32'] = multipletests(sf.p_raw, method='holm')[1]
    sf['criterion_passed'] = (sf.p_holm_32 < .05) & np.where(sf.test.eq('equivalence'), (sf.ci90_low > -.01) & (sf.ci90_high < .01), (sf.ci95_low > 0) | (sf.ci95_high < 0))
    return sf


def alpha_tables(d, stage):
    f = d.drop_duplicates(['analysis', 'transform', 'representation', 'repeat', 'outer_fold'])
    g = f.groupby(['analysis', 'transform', 'representation'])
    a = pd.DataFrame(dict(
        n_folds=g.size(),
        original_frac_at_old_boundary=g.alpha_original.apply(lambda s: np.mean(np.isclose(s, 1e-5) | np.isclose(s, 1e5))),
        extended_frac_at_old_boundary=g.extended_at_old_boundary.mean(),
        extended_frac_at_new_bound=g.extended_at_new_bound.mean(),
        extended_frac_lower_than_1e_5=g.alpha_extended.apply(lambda s: np.mean(s < 1e-5 * (1 - 1e-9))),
        extended_median_alpha=g.alpha_extended.median(), extended_max_expansions=g.n_extensions_extended.max())).reset_index()
    sel = pd.concat([f.groupby(['analysis', 'transform', 'representation', f'alpha_{e}']).size().rename('n_folds').reset_index()
                     .rename(columns={f'alpha_{e}': 'alpha'}).assign(estimator=e) for e in ['original', 'extended']])
    return a.assign(stage=stage), sel.assign(stage=stage)


def main():
    rows, alpha, sel, stores = [], [], [], {}
    for stage in ['representations', 'spatial', 'patch']:
        d, x = load(stage)
        (HERE / 'work' / stage).mkdir(parents=True, exist_ok=True)
        st, met = stores_and_metrics(x, HERE / 'work' / stage)
        stores[stage] = st
        a, s = alpha_tables(d, stage); alpha.append(a); sel.append(s)
        for (an, tr), store in st.items():
            for rep in sorted({c.split('|')[0] for c in store[0]}):
                r = dict(stage=stage, analysis=an, transform=tr, representation=rep)
                for e in EST:
                    m = met[(met.analysis == an) & (met['transform'] == tr) & (met.representation == f'{rep}|{e}')].iloc[0]
                    r.update({f'delta_r2_{e}': m.delta_r2, f'ci95_low_{e}': m.ci95_low, f'ci95_high_{e}': m.ci95_high})
                c = comparison(store, f'{rep}|extended', f'{rep}|original', 'two_sided_difference')
                r.update(diff_extended_minus_original=c['delta_r2_difference'], diff_ci95_low=c['ci95_low'], diff_ci95_high=c['ci95_high'])
                r['criterion_b'] = bool(abs(r['diff_extended_minus_original']) > .01 and (c['ci95_low'] > 0 or c['ci95_high'] < 0))
                rows.append(r)
    m = pd.DataFrame(rows).merge(pd.concat(alpha), on=['stage', 'analysis', 'transform', 'representation'], how='left')
    m.to_csv(HERE / 'alpha_metrics.csv', index=False, float_format='%.6g')
    pd.concat(sel).to_csv(HERE / 'alpha_selected.csv', index=False)

    # Holm38: original recomputed (checked against stored) and extended
    rs = stores['representations']
    metr = pd.read_csv(HERE / 'work/representations/representation_metrics.csv')
    fam = {e: representation_family({k: substore(v, e) for k, v in rs.items() if k[0] in ANALYSES}, submetrics(metr, e)) for e in ['original', 'extended']}
    h38 = pd.read_csv(S / 'representations/original_Holm38_comparisons.csv')
    key = ['analysis', 'representation', 'reference', 'test']
    chk = fam['original'].merge(h38, on=key, suffixes=('', '_stored'))
    assert len(chk) == 38 and np.allclose(chk.delta_r2_difference, chk.delta_r2_difference_stored, atol=1e-6) \
        and (chk.criterion_passed == chk.criterion_passed_stored).all()
    b38 = h38[key + ['delta_r2_difference', 'ci95_low', 'ci95_high', 'p_holm_38', 'criterion_passed']].merge(
        fam['extended'][key + ['delta_r2_difference', 'ci95_low', 'ci95_high', 'p_holm_38', 'criterion_passed']], on=key, suffixes=('_original', '_extended'))
    b38['flip'] = b38.criterion_passed_original != b38.criterion_passed_extended
    b38.to_csv(HERE / 'holm38_both.csv', index=False, float_format='%.6g')

    # Holm32
    ss = stores['spatial']
    f32 = {e: holm32({k: substore(v, e) for k, v in ss.items()}) for e in ['original', 'extended']}
    h32 = pd.read_csv(S / 'spatial/original_Holm32_comparisons.csv')
    k32 = ['analysis', 'transform', 'representation', 'reference', 'test']
    chk = f32['original'].merge(h32, on=k32, suffixes=('', '_stored'))
    assert len(chk) == 32 and np.allclose(chk.delta_r2_difference, chk.delta_r2_difference_stored, atol=1e-6) \
        and (chk.criterion_passed == chk.criterion_passed_stored).all()
    cols = ['delta_r2_difference', 'ci95_low', 'ci95_high', 'ci90_low', 'ci90_high', 'p_holm_32', 'criterion_passed']
    b32 = h32[k32 + cols].merge(f32['extended'][k32 + cols], on=k32, suffixes=('_original', '_extended'))
    b32['flip'] = b32.criterion_passed_original != b32.criterion_passed_extended
    b32.to_csv(HERE / 'holm32_both.csv', index=False, float_format='%.6g')

    # depth series: gains (CI excludes 0) and 6 vs 21 non-inferiority (p < .05)
    ds = []
    for an in ANALYSES:
        for e in ['original', 'extended']:
            st = substore(rs[(an, 'log')], e)
            for name, ref, test, margin in [('R-col-full', 'R-col-mean', 'superiority', 0.), ('R-col-pca-3', 'R-col-mean', 'superiority', 0.),
                                            ('R-col-pts-6', 'R-col-full', 'noninferiority', -.01), ('R-col-pca-3', 'R-col-full', 'noninferiority', -.01)]:
                c = comparison(st, name, ref, test, margin)
                j = (np.sign(c['delta_r2_difference']) if (c['ci95_low'] > 0 or c['ci95_high'] < 0) else 0) if test == 'superiority' else bool(c['p_raw'] < .05)
                ds.append(dict(analysis=an, estimator=e, judgement=j, **c))
    ds = pd.DataFrame(ds)
    exl = pd.read_csv(S / 'exploratory_full_PCA3_minus_column_mean.csv').query("cohort == 'main'")
    for r in exl.itertuples():
        o = ds[(ds.analysis == r.analysis) & (ds.estimator == 'original') & (ds.representation == r.representation) & (ds.reference == 'R-col-mean')].iloc[0]
        assert np.isclose(o.delta_r2_difference, r.delta_r2_difference, atol=1e-6)
    w = ds.pivot_table(index=['analysis', 'representation', 'reference', 'test'], columns='estimator',
                       values=['delta_r2_difference', 'ci95_low', 'ci95_high', 'p_raw', 'judgement'], aggfunc='first')
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    w = w.reset_index()
    w['flip'] = w.judgement_original != w.judgement_extended
    w.to_csv(HERE / 'depth_series_both.csv', index=False, float_format='%.6g')

    # spatial vs ico4 (two-sided difference), plus patch
    sv = []
    for e in ['original', 'extended']:
        for (an, tr), st in ss.items():
            if an not in ANALYSES: continue
            s = substore(st, e)
            for name in ['ico3', 'ico5', 'fsaverage', 'DK', 'Schaefer100', 'Schaefer200', 'Schaefer400']:
                sv.append(dict(estimator=e, analysis=an, transform=tr, **comparison(s, name, 'ico4', 'two_sided_difference')))
            if tr == 'log':
                a, ab, v, vb = substore(stores['patch'][(an, 'log')], e)
                comb = (pd.concat([a, s[0][['ico4']]], axis=1), dict(ab, ico4=s[1]['ico4']), v, vb)
                assert a.index.equals(s[0].index)
                sv.append(dict(estimator=e, analysis=an, transform=tr, **comparison(comb, 'patch', 'ico4', 'two_sided_difference')))
    pd.DataFrame(sv).to_csv(HERE / 'spatial_vs_ico4.csv', index=False, float_format='%.6g')

    # RESULTS.md
    fa = [f'- Holm38: {int(b38.flip.sum())}/38 judgements flip.'] + [f'  - {r.analysis} {r.representation} vs {r.reference} ({r.test}): {r.criterion_passed_original} → {r.criterion_passed_extended}' for r in b38[b38.flip].itertuples()]
    fa += [f'- Holm32: {int(b32.flip.sum())}/32 judgements flip.'] + [f'  - {r.analysis} {r.transform} {r.representation} vs ico4 ({r.test}): {r.criterion_passed_original} → {r.criterion_passed_extended}' for r in b32[b32.flip].itertuples()]
    fa += [f'- Depth gain and 6-point non-inferiority: {int(w.flip.sum())}/{len(w)} judgements flip.'] + [f'  - {r.analysis} {r.representation} vs {r.reference} ({r.test}): {r.judgement_original} → {r.judgement_extended}' for r in w[w.flip].itertuples()]
    b = m[m.criterion_b]
    fb = [f'- {len(b)} of {len(m)} representation × version × transform rows have |Δ| > 0.01 with a 95% CI excluding 0.'] + \
         [f'  - {r.stage} {r.analysis} {r.transform} {r.representation}: Δ = {r.diff_extended_minus_original:+.4f} [{r.diff_ci95_low:+.4f}, {r.diff_ci95_high:+.4f}]' for r in b.itertuples()]
    a_flag = bool(b38.flip.any() or b32.flip.any() or w.flip.any())
    verdict = 'Sensitive' if a_flag or len(b) else 'Not sensitive'
    amax = m.loc[m.diff_extended_minus_original.abs().idxmax()]
    txt = ['# S3-6 α-grid sensitivity — results', '', 'Record: `PLAN.md` (commit 9c61671). Judgement per PLAN.md section 3.', '',
           f'Reproduction check: original rule re-applied to recomputed kernels matches stored R6 α in all folds; max |prediction difference| '
           f'{max(load(s)[0].check_pred_absdiff.max() for s in ["representations", "spatial", "patch"]):.1e} years.', '',
           '## (a) Prespecified judgements', '', *fa, '', f'(a) met: {"yes" if a_flag else "no"}.', '',
           '## (b) ΔR² change > 0.01 with CI excluding 0', '', *fb, '',
           f'Largest |Δ|: {amax["stage"]} {amax["analysis"]} {amax["transform"]} {amax["representation"]}, {amax.diff_extended_minus_original:+.4f} '
           f'[{amax.diff_ci95_low:+.4f}, {amax.diff_ci95_high:+.4f}].', '', f'(b) met: {"yes" if len(b) else "no"}.', '',
           f'## Judgement: **{verdict}**', '',
           ('Per PLAN.md section 4: later new analyses use the original estimator; extended results go to the supplement.' if verdict == 'Not sensitive' else
            'Per PLAN.md section 4: prespecified conclusions stay on the original estimator, extended results reported alongside as post hoc '
            'sensitivity; later new analyses use the extended estimator, and existing representations in the same tables are recomputed with it.'), '',
           'Files: `alpha_metrics.csv`, `alpha_selected.csv`, `holm38_both.csv`, `holm32_both.csv`, `depth_series_both.csv`, `spatial_vs_ico4.csv`.', '']
    (HERE / 'RESULTS.md').write_text('\n'.join(txt))
    print('\n'.join(txt))


if __name__ == '__main__':
    main()
