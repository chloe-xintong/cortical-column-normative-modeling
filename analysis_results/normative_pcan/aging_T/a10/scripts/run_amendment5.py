"""Post-hoc A10 Amendment 5: young normative PC2 validation and PC3 control."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata, spearmanr
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
OUT = HERE / 'amendment5_pc_validation'
sys.path.insert(0, str(REPO))
from analysis_results.figure6_modeling import pca_n, task4, v4z
from run_baseline import mean_maps, residual_rank, sphere_coords, spins, test
import run_baseline
from run_sensitivity import residualize


def score_maps(atlas):
    c = v4z.cohort(False)
    young = np.flatnonzero(~c['older'])
    assert len(young) == 37
    ly = task4.transform_profiles(c['y'][young], 'log')
    basis, _ = pca_n.pca_basis(ly - pca_n.node_mean(ly))
    assert basis[:7, 1].mean() < basis[14:, 1].mean()
    basis[:, 1] *= -1
    subject = ly @ basis[:, 1:3]
    node = np.nanmean(subject, axis=0)
    node -= np.nanmean(node, axis=0)
    exported = pd.read_csv(REPO / 'analysis_results/figure6_modeling/pca_n_notebook/figures/data/FigS3_PCAN_scores_young_CN.csv')
    assert np.array_equal(exported.node_position, atlas.node_position)
    assert np.allclose(node, exported[['PC2', 'PC3']].to_numpy(), equal_nan=True, atol=1e-9)
    regions = atlas.region.to_numpy(str)
    _, dk = mean_maps(node[None, :, :], regions)
    draws = np.load(HERE / 'baseline_bootstrap_indices.npz')['indices']
    assert draws.shape == (2000, 37)
    boot = np.empty((len(draws), len(atlas), 2), np.float32)
    for i, ix in enumerate(draws):
        z = np.nanmean(subject[ix], axis=0)
        boot[i] = z - np.nanmean(z, axis=0)
    names = np.unique(regions)
    boot_dk = np.stack([np.nanmean(boot[:, regions == r], axis=1) for r in names], axis=1)
    return node, dk, boot, boot_dk


def baseline_tests(atlas, dk_atlas, node, dk, boot, boot_dk, xyz, cen):
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209+i)).as_matrix() for i in range(1000)]
    rows = []
    run_baseline.SPIN_CACHE.clear()
    names = dk_atlas.region.to_numpy(str)
    for level, tab, values, draws, coords, hemi in [
        ('node', atlas, node, boot, xyz, atlas.hemisphere.to_numpy(str)),
        ('dk', dk_atlas, dk, boot_dk, cen, dk_atlas.hemisphere.to_numpy(str))]:
        controls = tab[['mean_local_thickness_mm', 'template_sulc']].to_numpy(float) if level == 'node' else np.stack([
            atlas.groupby('region').mean_local_thickness_mm.mean().loc[names].to_numpy(),
            atlas.groupby('region').template_sulc.mean().loc[names].to_numpy()], axis=1)
        for j, outcome in enumerate(('PC2', 'PC3')):
            for col, at in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
                if outcome == 'PC3' and at != 'mesulam':
                    continue
                labels = tab[col].to_numpy(object)
                res = test(values[:, j], labels, controls, at+'_omnibus', coords, hemi, rotations)
                rows.append(dict(level=level, outcome=outcome, atlas=at, test='omnibus', class_name='', **res))
                for name in sorted(set(labels[pd.notna(labels)]) - {'mixed'}):
                    use = labels == name
                    bs = np.nanmean(draws[:, use, j], axis=1)
                    rows.append(dict(level=level, outcome=outcome, atlas=at, test='class_mean', class_name=name,
                                     estimate=float(np.nanmean(values[use, j])), metric='mean', spin_p=np.nan,
                                     n_spatial_units=int(use.sum()), ci95_low=float(np.nanpercentile(bs, 2.5)),
                                     ci95_high=float(np.nanpercentile(bs, 97.5))))
            if outcome == 'PC2':
                iv = tab.layer_iv_fraction.to_numpy(float) if level == 'node' else tab.layer_iv_fraction_mean.to_numpy(float)
                for spec in ('iv_spearman', 'iv_partial'):
                    res = test(values[:, j], iv, controls, spec, coords, hemi, rotations)
                    rows.append(dict(level=level, outcome=outcome, atlas='layer_iv', test=spec, class_name='', **res))
    return pd.DataFrame(rows)


def extension_tests(atlas, dk_atlas, node, dk, xyz, cen):
    ref_n = pd.read_csv(HERE / 'extension_maps_nodes.csv')
    ref_d = pd.read_csv(HERE / 'extension_maps_dk.csv').sort_values('region')
    assert np.array_equal(ref_n.node_position, atlas.node_position)
    assert np.array_equal(ref_d.region, dk_atlas.region)
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209+i)).as_matrix() for i in range(10000)]
    rows, cache = [], {}
    maps = ['hist_g1', 'supragranular_share', 'infragranular_share', 'supra_infra_ratio', 't1w_t2w']
    for level, ref, scores, coords, hemi in [
        ('node', ref_n, node, xyz, atlas.hemisphere.to_numpy(str)),
        ('dk', ref_d, dk, cen, dk_atlas.hemisphere.to_numpy(str))]:
        th = ref.young_thickness_mm.to_numpy(float)
        for j, outcome in enumerate(('PC2', 'PC3')):
            for mapname in maps if outcome == 'PC2' else ['t1w_t2w']:
                x, y = ref[mapname].to_numpy(float), scores[:, j]
                valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(th)
                key = (level, valid.tobytes())
                if key not in cache:
                    cache[key] = spins(coords, hemi, valid, rotations)
                ix = cache[key]
                xx, yy, tt = x[valid], y[valid], th[valid]
                for version in ('raw', 'thickness_controlled'):
                    if version == 'raw':
                        a, b = rankdata(xx), rankdata(yy)
                    else:
                        a, b = residual_rank(xx, tt[:, None]), residual_rank(yy, tt[:, None])
                    a, b = [(v-v.mean())/np.linalg.norm(v-v.mean()) for v in (a, b)]
                    obs = float(a @ b)
                    null = np.array([a[k] @ b for k in ix])
                    p = (1 + np.count_nonzero(np.abs(null) >= abs(obs))) / (len(ix)+1)
                    rows.append(dict(level=level, outcome=outcome, reference_map=mapname, version=version,
                                     rho=obs, spin_p=p, n_spatial_units=int(valid.sum()),
                                     n_unique_spins=len({tuple(k) for k in ix})))
                print('extension', level, outcome, mapname, flush=True)
    return pd.DataFrame(rows)


def sensitivity_s1(atlas, dk_atlas, node, dk, xyz, cen):
    ref_n = pd.read_csv(HERE/'extension_maps_nodes.csv')
    ref_d = pd.read_csv(HERE/'extension_maps_dk.csv').sort_values('region')
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209+i)).as_matrix() for i in range(1000)]
    rows = []
    run_baseline.SPIN_CACHE.clear()
    for level, tab, values, ref, coords, hemi in [
        ('node', atlas, node[:, 0], ref_n, xyz, atlas.hemisphere.to_numpy(str)),
        ('dk', dk_atlas, dk[:, 0], ref_d, cen, dk_atlas.hemisphere.to_numpy(str))]:
        thick = ref.young_thickness_mm.to_numpy(float)
        sulc = atlas.template_sulc.to_numpy(float) if level == 'node' else atlas.groupby('region').template_sulc.mean().loc[dk_atlas.region].to_numpy(float)
        residual = residualize(values, thick)
        controls = np.stack([thick, sulc], axis=1)
        for col, at in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
            res = test(residual, tab[col].to_numpy(object), controls, at+'_omnibus', coords, hemi, rotations)
            rows.append(dict(level=level, outcome='PC2', atlas=at, test='omnibus', **res))
        iv = tab.layer_iv_fraction.to_numpy(float) if level == 'node' else tab.layer_iv_fraction_mean.to_numpy(float)
        for spec in ('iv_spearman', 'iv_partial'):
            res = test(residual, iv, sulc[:, None] if spec == 'iv_partial' else controls, spec, coords, hemi, rotations)
            rows.append(dict(level=level, outcome='PC2', atlas='layer_iv', test=spec, **res))
    out = pd.DataFrame(rows)
    old = pd.read_csv(HERE/'sensitivity_results.csv')
    assert len(old) == 152
    ps = old.spin_p.to_numpy().copy()
    for idx, r in old[(old.sensitivity == 'S1') & (old.outcome == 'depth_contrast')].iterrows():
        n = out[(out.level == r.level) & (out.atlas == r.atlas) & (out.test == r.test)].iloc[0]
        ps[idx] = n.spin_p
    qs = multipletests(ps, method='fdr_bh')[1]
    comp = []
    for idx, r in old[(old.sensitivity == 'S1') & (old.outcome == 'depth_contrast')].iterrows():
        sel = (out.level == r.level) & (out.atlas == r.atlas) & (out.test == r.test)
        out.loc[sel, 'q_replacement_BH152'] = qs[idx]
        n = out[sel].iloc[0]
        comp.append(dict(family='A10 S1 thickness', level=r.level, reference=r.atlas, test=r.test,
                         version='outcome_residualized', class_name='', original_estimate=r.estimate,
                         original_p=r.spin_p, original_q=r.q_BH_sensitivity152,
                         pc2_estimate=n.estimate, pc2_p=n.spin_p, pc2_q=n.q_replacement_BH152))
    old_classes = pd.read_csv(HERE/'sensitivity_class_means_fixed.csv')
    old_dk_classes = pd.read_csv(HERE/'sensitivity_class_means_S1_dk_fixed.csv')
    old_classes = pd.concat([old_classes[old_classes.level == 'node'], old_dk_classes[old_dk_classes.level == 'dk']])
    for level, tab, values, ref in [('node', atlas, node[:, 0], ref_n), ('dk', dk_atlas, dk[:, 0], ref_d)]:
        residual = residualize(values, ref.young_thickness_mm.to_numpy(float))
        for col, at in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
            labels = tab[col].to_numpy(object)
            for name in sorted(set(labels[pd.notna(labels)]) - {'mixed'}):
                old_row = old_classes[(old_classes.sensitivity == 'S1') & (old_classes.outcome == 'depth_contrast') &
                                      (old_classes.level == level) & (old_classes.atlas == at) &
                                      (old_classes.class_name == name)].iloc[0]
                comp.append(dict(family='A10 S1 class', level=level, reference=at, test='class_mean',
                                 version='outcome_residualized', class_name=name,
                                 original_estimate=old_row.estimate, original_p=np.nan, original_q=np.nan,
                                 pc2_estimate=float(np.nanmean(residual[labels == name])),
                                 pc2_p=np.nan, pc2_q=np.nan))
    return out, pd.DataFrame(comp)


def pc3_mesulam_s1(atlas, dk_atlas, node, dk, xyz, cen):
    refs = [pd.read_csv(HERE/'extension_maps_nodes.csv'),
            pd.read_csv(HERE/'extension_maps_dk.csv').sort_values('region')]
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209+i)).as_matrix() for i in range(1000)]
    run_baseline.SPIN_CACHE.clear()
    rows = []
    for (level, tab, vals, coords, hemi), ref in zip([
        ('node', atlas, node[:, 1], xyz, atlas.hemisphere.to_numpy(str)),
        ('dk', dk_atlas, dk[:, 1], cen, dk_atlas.hemisphere.to_numpy(str))], refs):
        thick = ref.young_thickness_mm.to_numpy(float)
        sulc = atlas.template_sulc.to_numpy(float) if level == 'node' else atlas.groupby('region').template_sulc.mean().loc[dk_atlas.region].to_numpy(float)
        y = residualize(vals, thick)
        labs = tab.mesulam_level.to_numpy(object)
        res = test(y, labs, np.stack([thick, sulc], axis=1), 'mesulam_omnibus', coords, hemi, rotations)
        rows.append(dict(level=level, outcome='PC3', atlas='mesulam', test='omnibus', class_name='', **res))
        for name in sorted(set(labs[pd.notna(labs)]) - {'mixed'}):
            use = labs == name
            rows.append(dict(level=level, outcome='PC3', atlas='mesulam', test='class_mean', class_name=name,
                             estimate=float(np.nanmean(y[use])), metric='mean', spin_p=np.nan,
                             n_spatial_units=int(use.sum())))
    return pd.DataFrame(rows)


def pc3_bh8(base, ext, s1_pc3):
    bidx = base.index[(base.outcome == 'PC3') & base.spin_p.notna()]
    eidx = ext.index[ext.outcome == 'PC3']
    sidx = s1_pc3.index[s1_pc3.spin_p.notna()]
    ps = np.r_[base.loc[bidx, 'spin_p'], ext.loc[eidx, 'spin_p'], s1_pc3.loc[sidx, 'spin_p']]
    assert len(ps) == 8
    qs = multipletests(ps, method='fdr_bh')[1]
    base.loc[bidx, 'q_PC3_BH8'] = qs[:len(bidx)]
    ext.loc[eidx, 'q_PC3_BH8'] = qs[len(bidx):len(bidx)+len(eidx)]
    s1_pc3.loc[sidx, 'q_PC3_BH8'] = qs[-len(sidx):]
    base = base.drop(columns='q_PC3_BH6')
    ext = ext.drop(columns='q_PC3_BH6')
    return base, ext, s1_pc3


def q_and_comparison(base, ext):
    old_b = pd.concat([pd.read_csv(HERE / 'baseline_results.csv'), pd.read_csv(HERE / 'aging_results.csv')], ignore_index=True)
    tests = old_b[old_b.spin_p.notna()].copy()
    assert len(tests) == 64
    original = tests[tests.outcome.eq('depth_contrast') & tests.level.isin(('node', 'dk'))]
    assert len(original) == 8
    replacement = tests.spin_p.to_numpy().copy()
    for idx, r in original.iterrows():
        new = base[(base.outcome == 'PC2') & (base.level == r.level) & (base.atlas == r.atlas) & (base.test == r.test)].iloc[0]
        replacement[tests.index.get_loc(idx)] = new.spin_p
    q64 = multipletests(replacement, method='fdr_bh')[1]
    for idx, r in original.iterrows():
        sel = (base.outcome == 'PC2') & (base.level == r.level) & (base.atlas == r.atlas) & (base.test == r.test)
        base.loc[sel, 'q_replacement_BH64'] = q64[tests.index.get_loc(idx)]
    old_e = pd.read_csv(HERE / 'extension_results_long.csv')
    assert len(old_e) == 60
    rep = old_e.spin_p.to_numpy().copy()
    for idx, r in old_e[old_e.outcome.eq('depth_contrast')].iterrows():
        new = ext[(ext.outcome == 'PC2') & (ext.level == r.level) &
                  (ext.reference_map == r.reference_map) & (ext.version == r.version)].iloc[0]
        rep[idx] = new.spin_p
    q60 = multipletests(rep, method='fdr_bh')[1]
    for idx, r in old_e[old_e.outcome.eq('depth_contrast')].iterrows():
        sel = (ext.outcome == 'PC2') & (ext.level == r.level) & (ext.reference_map == r.reference_map) & (ext.version == r.version)
        ext.loc[sel, 'q_replacement_BH60'] = q60[idx]
    pc3 = pd.concat([base[(base.outcome == 'PC3') & base.spin_p.notna()].spin_p,
                     ext[ext.outcome == 'PC3'].spin_p])
    assert len(pc3) == 6
    q3 = multipletests(pc3.to_numpy(), method='fdr_bh')[1]
    for idx, q in zip(pc3.index[:2], q3[:2]):
        base.loc[idx, 'q_PC3_BH6'] = q
    for idx, q in zip(pc3.index[2:], q3[2:]):
        ext.loc[idx, 'q_PC3_BH6'] = q
    cmp = []
    for _, r in original.iterrows():
        n = base[(base.outcome == 'PC2') & (base.level == r.level) & (base.atlas == r.atlas) & (base.test == r.test)].iloc[0]
        cmp.append(dict(family='A10 atlas', level=r.level, reference=r.atlas, test=r.test, version='original',
                        class_name='', original_estimate=r.estimate, original_p=r.spin_p, original_q=r.q_BH_64,
                        pc2_estimate=n.estimate, pc2_p=n.spin_p, pc2_q=n.q_replacement_BH64))
    for _, r in old_b[(old_b.outcome == 'depth_contrast') & (old_b.test == 'class_mean')].iterrows():
        n = base[(base.outcome == 'PC2') & (base.level == r.level) & (base.atlas == r.atlas) &
                 (base.test == 'class_mean') & (base.class_name == r.class_name)].iloc[0]
        cmp.append(dict(family='A10 atlas class', level=r.level, reference=r.atlas, test='class_mean',
                        version='original', class_name=r.class_name, original_estimate=r.estimate,
                        original_p=np.nan, original_q=np.nan, pc2_estimate=n.estimate, pc2_p=np.nan, pc2_q=np.nan))
    for _, r in old_e[old_e.outcome.eq('depth_contrast')].iterrows():
        n = ext[(ext.outcome == 'PC2') & (ext.level == r.level) &
                (ext.reference_map == r.reference_map) & (ext.version == r.version)].iloc[0]
        cmp.append(dict(family='A10 extension', level=r.level, reference=r.reference_map, test='spearman',
                        version=r.version, class_name='', original_estimate=r.rho, original_p=r.spin_p,
                        original_q=r.q_BH_60, pc2_estimate=n.rho, pc2_p=n.spin_p, pc2_q=n.q_replacement_BH60))
    return base, ext, pd.DataFrame(cmp)


def figures(base, atlas, dk_atlas, node, dk):
    # Standardize each map across nodes to give both figures identical axes and layout.
    sys.path.insert(0, str(REPO / 'analysis_results/summary_notebook'))
    import paper1_plot_style as style
    order = {'economo': style.VON_ECONOMO, 'mesulam': style.MESULAM}
    orig = pd.read_csv(HERE / 'baseline_results.csv')
    old_node = pd.read_csv(HERE / 'baseline_node_maps.csv').depth_contrast.to_numpy(float)
    old_dk = pd.read_csv(HERE / 'baseline_dk_maps.csv').sort_values('region').depth_contrast.to_numpy(float)
    for name, results, yn, yd, ylabel in [('PC2', base, node[:, 0], dk[:, 0], 'Young PCA-N PC2 (centered node SD)'),
                                           ('outer_minus_inner', orig, old_node, old_dk, 'Outer − inner MD (centered node SD)')]:
        outcome = 'PC2' if name == 'PC2' else 'depth_contrast'
        sd = float(np.nanstd(yn))
        offset = float(np.nanmean(yn))
        style.configure()
        fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 82/25.4), gridspec_kw={'width_ratios':[1,1,1.25]})
        for ax, at, color in [(axes[0], 'economo', style.PAL['blue']), (axes[1], 'mesulam', style.PAL['orange'])]:
            part = results[(results.outcome == outcome) & (results.atlas == at) & (results.test == 'class_mean')]
            om = results[(results.outcome == outcome) & (results.atlas == at) & (results.test == 'omnibus')].set_index('level')
            for level, mark, shift in [('node', 'o', -.11), ('dk', '^', .11)]:
                d = part[part.level == level].set_index('class_name').loc[list(order[at])]
                x, lo, hi = [(d[k].to_numpy(float)-offset)/sd for k in ('estimate', 'ci95_low', 'ci95_high')]
                y = np.arange(len(x)) + shift
                ax.errorbar(x, y, xerr=np.vstack([x-lo, hi-x]), fmt=mark, ms=3.5,
                            mfc=color if level == 'node' else 'white', mec=color, color=color,
                            ecolor=color, elinewidth=.7, capsize=1.5, ls='none',
                            label='Nodes' if level == 'node' else 'DK regions')
            ax.set_yticks(range(len(order[at])), order[at]); ax.invert_yaxis()
            ax.axvline(0, color='.6', lw=.5, ls='--'); ax.set_xlim(-1.5, 1.5)
            ax.set_title(('von Economo types' if at == 'economo' else 'Mesulam levels') +
                         f"\nomnibus spin p: nodes {om.loc['node'].spin_p:.3f}, DK {om.loc['dk'].spin_p:.3f}", fontsize=7)
            ax.set_xlabel(ylabel); ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles[:2], labels[:2], frameon=False, fontsize=6, loc='lower center', bbox_to_anchor=(.33, 0), ncol=2)
        ax = axes[2]
        ax.scatter(atlas.layer_iv_fraction, (yn-offset)/sd, s=1.5, color=style.PAL['green'], alpha=.12, rasterized=True)
        ax.scatter(dk_atlas.layer_iv_fraction_mean, (yd-offset)/sd, s=12, facecolor='white', edgecolor=style.PAL['dark_green'], lw=.6)
        for level, pos in [('node', .96), ('dk', .88)]:
            r = results[(results.outcome == outcome) & (results.level == level) &
                        (results.atlas == 'layer_iv') & (results.test == 'iv_spearman')].iloc[0]
            ax.text(.02, pos, f'{level}: ρ = {r.estimate:.2f}, spin p = {r.spin_p:.3f}', transform=ax.transAxes, fontsize=6, va='top')
        ax.set(xlabel='BigBrain layer-IV share', ylabel=ylabel, title='Continuous granularity', ylim=(-3, 5.5))
        fig.subplots_adjust(left=.08, right=.99, bottom=.25, top=.91, wspace=.48)
        with plt.rc_context({'savefig.bbox': None}):
            fig.savefig(OUT / f'Fig_A10_validation_{name}.pdf')
            fig.savefig(OUT / f'Fig_A10_validation_{name}.png', dpi=300)
        plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    node, dk, boot, boot_dk = score_maps(atlas)
    pd.DataFrame({'node_position': atlas.node_position, 'PC2': node[:, 0], 'PC3': node[:, 1]}).to_csv(OUT/'young_pc_node_maps.csv', index=False)
    pd.DataFrame({'region': dk_atlas.region, 'PC2': dk[:, 0], 'PC3': dk[:, 1]}).to_csv(OUT/'young_pc_dk_maps.csv', index=False)
    xyz, cen = sphere_coords(atlas, atlas.region.to_numpy(str))
    base = baseline_tests(atlas, dk_atlas, node, dk, boot, boot_dk, xyz, cen)
    s1, s1_comparison = sensitivity_s1(atlas, dk_atlas, node, dk, xyz, cen)
    s1_pc3 = pc3_mesulam_s1(atlas, dk_atlas, node, dk, xyz, cen)
    ext = extension_tests(atlas, dk_atlas, node, dk, xyz, cen)
    base, ext, comparison = q_and_comparison(base, ext)
    base, ext, s1_pc3 = pc3_bh8(base, ext, s1_pc3)
    comparison = pd.concat([comparison, s1_comparison], ignore_index=True)
    a4 = pd.read_csv(HERE/'amendment4_per_atlas_q.csv')
    comparison['original_q_highres'] = np.nan
    comparison['original_q_per_atlas'] = np.nan
    for idx, row in comparison.iterrows():
        if row.family not in ('A10 atlas', 'A10 S1 thickness'):
            continue
        analysis = 'primary' if row.family == 'A10 atlas' else 'S1'
        found = a4[(a4.analysis == analysis) & (a4.outcome == 'depth_contrast') &
                   (a4.level == row.level) & (a4.atlas == row.reference) & (a4.test == row.test)]
        assert len(found) == 1
        comparison.loc[idx, 'original_q_highres'] = found.iloc[0].q_family_with_10000
        comparison.loc[idx, 'original_q_per_atlas'] = found.iloc[0].q_per_atlas
    base.to_csv(OUT/'atlas_results.csv', index=False)
    s1.to_csv(OUT/'thickness_s1_results.csv', index=False)
    s1_pc3.to_csv(OUT/'pc3_mesulam_thickness_s1.csv', index=False)
    ext.to_csv(OUT/'extension_results.csv', index=False)
    comparison.to_csv(OUT/'original_vs_PC2.csv', index=False)
    figures(base, atlas, dk_atlas, node, dk)
    (OUT/'metadata.json').write_text(json.dumps({'plan_commit':'ef34757', 'plan_clarification_commit':'2d4b5d2', 'status':'post hoc',
        'young_n':37, 'bootstrap_draws':2000, 'atlas_spins':1000, 'extension_spins':10000,
        'spin_seed':'20261209 + i', 'pc2_orientation':'positive outer > inner',
        'q':'PC2 replacement in original 64-test, S1 152-test, and extension 60-test families; PC3 separate BH8',
        'score_source':'figure6_modeling/pca_n_notebook/figures/data/FigS3_PCAN_scores_young_CN.csv'}, indent=2)+'\n')
    print(comparison.to_string(index=False))


if __name__ == '__main__':
    main()
