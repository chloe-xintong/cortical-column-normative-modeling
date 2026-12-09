"""Plotting code copied from the original figure scripts, adapted only to (1) read the saved
result tables instead of argparse inputs and (2) save into summary_notebook/figures.
Each cell names its origin so the plotting code can be adjusted here."""
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
STYLE_SRC = (REPO / 'qc/publication_style.py').read_text()

PATHS = r'''
# ---- Source locations (all read-only) ----
X = Path('/mnt/newStor/paros/paros_WORK/xintong')
F2 = X/'results/qc/template_registration_comparison'
F2FULL = F2/'figure2_full_cohort_fsaverage'
F2METHOD = F2/'figure2_method_comparison_fsaverage'
F3 = X/'results/figure3_depth_thickness_coverage95'
F4 = X/'result/cortical_trajectory_analysis/analysis_results/figure4/outputs/coverage95_pass_313'
F6 = ROOT/'analysis_results/figure6_modeling/outputs'
F7OLD = X/'result/cortical_trajectory_analysis/analysis_results/figure7/outputs'
NPC = ROOT/'analysis_results/normative_pcan'
FSAVERAGE = Path('/home/apps/freesurfer/subjects/fsaverage')
FSAVERAGE4_SURF = Path('/home/apps/freesurfer/subjects/fsaverage4/surf')
import warnings, nibabel as nib, nibabel.freesurfer.io as fsio
from nilearn.plotting import plot_surf_stat_map
from matplotlib import colors as mcolors
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator, ScalarFormatter

def S(stem):
    """Output stem inside summary_notebook/figures."""
    return FIG/stem

def used(*paths):
    """Record source files in the manifest; return True when all exist."""
    ok = True
    for p in paths:
        p = Path(p)
        if p.exists():
            try: c = commit_of(p)
            except Exception: c = ''
            manifest.append({'source_file': str(p), 'modified_utc': datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(), 'commit': c})
        else:
            ok = False; issues.append(f'Missing: {p}'); display(Markdown(f'**Pending / not found:** `{p}`'))
    return ok

def fig_row(sec, title, orig, stem, sources, placement=None):
    st = dict(statuses).get(sec, '')
    migration.append({'new_section': sec, 'panel_title': title, 'original_figure': orig, 'new_figure_number': '',
                      'placement': placement or ('pending decision' if sec.startswith(('6','7')) else 'main'),
                      'status': st, 'figure_file': stem+'.png', 'source_files': ';'.join(map(str, sources)), 'commit': ''})

def key_numbers(sec, rows, expected=None):
    """Show key numbers read from source files (rounding only). rows: list of dicts with
    'quantity', 'value', 'source'. expected: {quantity: value string} from the brief, compared after rounding."""
    t = pd.DataFrame(rows)
    t.to_csv(TAB/f"S{sec.replace('.','')}_key_numbers.csv", index=False)
    display(Markdown(f'**Key numbers ({sec})**')); display(t)
    for q, (val, ndp) in (expected or {}).items():
        got = t.loc[t.quantity.eq(q), 'value']
        if len(got) and round(float(got.iloc[0]), ndp) != round(val, ndp):
            issues.append(f'{sec}: {q} reads {float(got.iloc[0]):.{ndp+1}f}; brief lists {val}')
'''

# ---------------------------------------------------------------- 1.1
C11 = r'''
# 1.1 Registration QC — copied from analysis_results/figure2/figure2_registration_qc.py::plot_registration_cost
# (only the output path changed). Note: the "Figure2C_final_bbregister_cost" image has no generator in the repo,
# so this section uses the Figure 2C plot whose code exists.
reg_table_p = F2METHOD/'tables/figure2C_registration_cost_by_subject.csv'
reg_summary_p = F2METHOD/'tables/figure2C_registration_cost_summary.csv'
if used(reg_table_p, reg_summary_p):
    table = pd.read_csv(reg_table_p, dtype={'subject_id': str}); summary = pd.read_csv(reg_summary_p)
    threshold = 3.5  # robust z threshold used by the original run (figure2_registration_qc.py default)
    def plot_registration_cost(table, summary, threshold):
        valid = table.loc[table["mincost_valid"]].sort_values("bbregister_mincost").copy()
        valid["rank"] = np.arange(1, len(valid) + 1)
        stats = summary.iloc[0]
        fig, ax = plt.subplots(figsize=(10, 4.8))
        styles = {"included/pass": ("#4B74B2", "o"), "review": ("#FC8C5A", "o"),
                  "not reviewed": ("#8C8C8C", "o"), "excluded/fail": ("#FC8C5A", "x")}
        for status, (color, marker) in styles.items():
            part = valid.loc[valid["plot_status"].eq(status)]
            if part.empty: continue
            ax.scatter(part["rank"], part["bbregister_mincost"], color=color, marker=marker, s=24, linewidth=1.0, label=status, zorder=3)
        outliers = valid.loc[valid["automatic_cost_outlier"]]
        ax.scatter(outliers["rank"], outliers["bbregister_mincost"], facecolors="none", edgecolors="black", s=70, linewidth=1.0, label="automatic cost outlier", zorder=4)
        labels = valid.loc[valid["automatic_cost_outlier"] | valid["plot_status"].eq("excluded/fail")].sort_values("bbregister_mincost")
        label_y = labels["bbregister_mincost"].to_numpy(copy=True)
        for index in range(1, len(label_y)):
            label_y[index] = max(label_y[index], label_y[index - 1] + 0.012)
        label_x = len(valid) + 8
        for row, y_position in zip(labels.itertuples(index=False), label_y):
            ax.annotate(row.subject_id, (row.rank, row.bbregister_mincost), xytext=(label_x, y_position), textcoords="data",
                        arrowprops={"arrowstyle": "-", "color": "#666666", "linewidth": 0.5}, va="center", fontsize=7)
        median, q25, q75 = stats["median_cost"], stats["q25_cost"], stats["q75_cost"]
        mad = np.median(np.abs(valid["bbregister_mincost"] - median))
        robust_cost_threshold = median + threshold * mad / 0.6745
        ax.axhspan(q25, q75, color="#4B74B2", alpha=0.10, label="cohort IQR")
        ax.axhline(median, color="#4B74B2", linestyle="--", linewidth=1.2)
        ax.axhline(robust_cost_threshold, color="black", linestyle="--", linewidth=1.0, label=f"robust z = {threshold:g}")
        ax.axhline(0.5, color="#FC8C5A", linestyle=":", linewidth=1.0, label="0.5 tutorial reference only")
        ax.set(title="T1–DWI Boundary-Based Registration Quality Across Subjects",
               xlabel="Subjects ranked by boundary-based registration cost",
               ylabel="bbregister minimum cost\n(Lower is better)", xlim=(0, len(valid) + 38))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.text(0.01, 0.98, (f"N valid={int(stats['n_with_readable_mincost'])}; outliers={int(stats['n_automatic_cost_outliers'])}; "
                             f"reviewed={int(stats['n_visually_reviewed'])}; excluded={int(stats['n_excluded'])}; "
                             f"missing/invalid={int(stats['n_missing_or_invalid_cost'])}"), transform=ax.transAxes, va="top", fontsize=8)
        fig.tight_layout()
        return fig
    stem = 'S11_Fig2C_registration_cost'
    fig = plot_registration_cost(table, summary, threshold)
    fig.savefig(S(stem).with_suffix('.png'), dpi=300, bbox_inches='tight'); fig.savefig(S(stem).with_suffix('.svg'), bbox_inches='tight'); plt.show(); plt.close(fig)
    fig_row('1.1', 'T1-DWI registration cost', 'Fig 2C', stem, [reg_table_p, reg_summary_p])
    s = summary.iloc[0]
    key_numbers('1.1', [{'quantity': k, 'value': s[k], 'source': reg_summary_p.name} for k in
                        ['n_with_readable_mincost', 'median_cost', 'q25_cost', 'q75_cost', 'n_automatic_cost_outliers', 'n_excluded']])
'''

# ---------------------------------------------------------------- 1.2
C12 = r'''
# 1.2 Method agreement — copied from analysis_results/figure2/plot_full_cohort.py (plot_all / plot_surface / violin_box);
# common cohort only; output paths changed.
NAMES = {'O2Column_vs_O3': 'O2-Column versus O3', 'O2FS_vs_O3': 'O2-FS versus O3'}
SURFACE_RANGES = {'O2Column_vs_O3': (.98, 1.), 'O2FS_vs_O3': (.8, 1.)}
SURFACE_CMAP = plt.colormaps['RdBu_r'].copy(); SURFACE_CMAP.set_bad(PALETTE['missing'])
COLORS = COMPARISON_COLORS
cohort = 'common_cohort'
metrics_p, curve_p = F2FULL/cohort/'subject_metrics.csv', F2FULL/cohort/'curvature_summary.csv'

def violin_box(ax, values, slug):
    subject_violin(ax, values, position=0, single_group=True, showfliers=True)
    ax.set(xticks=[], xlabel='')

def plot_surface(root, fsaverage, cohort, slug):
    vmin, vmax = SURFACE_RANGES[slug]
    fig = plt.figure(figsize=(7.09, 2.8)); axes = []
    for index, (h, hemi, view) in enumerate([('lh','left','lateral'), ('lh','left','medial'), ('rh','right','lateral'), ('rh','right','medial')]):
        table = pd.read_csv(root/cohort/f'{slug}_agreement_map_{h}.csv')
        values = table.mean_profile_r_fisher.to_numpy(dtype=float, copy=True)
        values[table.valid_subject_fraction.to_numpy() < .8] = np.nan
        ax = fig.add_subplot(1, 4, index+1, projection='3d'); axes.append(ax)
        mesh = fsio.read_geometry(fsaverage/'surf'/f'{h}.inflated'); sulc = fsio.read_morph_data(fsaverage/'surf'/f'{h}.sulc')
        plot_surf_stat_map(mesh, values, hemi=hemi, view=view, bg_map=sulc, bg_on_data=True, cmap=SURFACE_CMAP,
                           vmin=vmin, vmax=vmax, colorbar=False, axes=ax, figure=fig, title=f'{h.upper()} {view}')
        for collection in ax.collections: collection.set_rasterized(True)
        ax.set_title(f'{"Left" if h == "lh" else "Right"} {view}')
    fig.suptitle(f'Vertex-wise profile agreement: {NAMES[slug]}', fontweight='normal')
    fig.colorbar(plt.cm.ScalarMappable(norm=heatmap_norm("nonnegative", vmin=vmin, vmax=vmax), cmap=SURFACE_CMAP), ax=axes, shrink=.55, label='Fisher-mean profile r')
    return fig

if used(metrics_p, curve_p):
    data = pd.read_csv(metrics_p); curve = pd.read_csv(curve_p)
    with plt.rc_context({'font.family': 'sans-serif', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'}):
        apply_semantic_style()
        for slug, name in NAMES.items():
            short = slug.replace('_vs_O3', '')
            fig = plot_surface(F2FULL, FSAVERAGE, cohort, slug)
            save_publication_figure(fig, S(f'S12_Fig2A_{short}_vs_O3_surface')); plt.show(); plt.close(fig)
            fig_row('1.2', f'Vertex-wise agreement {name}', 'Fig 2A', f'S12_Fig2A_{short}_vs_O3_surface', [F2FULL/cohort/f'{slug}_agreement_map_lh.csv', F2FULL/cohort/f'{slug}_agreement_map_rh.csv'])

            fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.8), gridspec_kw={'width_ratios': [1, 1]})
            for ax, metric, ylabel in zip(axes, ['profile_r', 'profile_snmae_pct'], ['Subject median profile correlation', 'Subject median sNMAE (%)']):
                values = data.loc[data.comparison.eq(slug) & data.metric.eq(metric), 'subject_median'].dropna().to_numpy()
                violin_box(ax, values, slug); ax.set_ylabel(ylabel)
            fig.suptitle(f'Profile agreement: {name}', fontweight='normal'); fig.tight_layout(rect=(0, 0, 1, .92))
            save_publication_figure(fig, S(f'S12_Fig2A_{short}_vs_O3_agreement')); plt.show(); plt.close(fig)
            fig_row('1.2', f'Profile agreement {name}', 'Fig 2A', f'S12_Fig2A_{short}_vs_O3_agreement', [metrics_p])

            c = curve.loc[curve.comparison.eq(slug)].sort_values('curvature_bin')
            fig, ax = plt.subplots(figsize=(5.2, 3.25))
            ax.plot(c.median_curvature_across_subjects, c.median_mae_across_subjects, 'o-', color=COLORS[slug])
            ax.fill_between(c.median_curvature_across_subjects, c.q25_mae_across_subjects, c.q75_mae_across_subjects,
                            color=PALETTE['light_blue'] if slug == 'O2FS_vs_O3' else COLORS[slug], alpha=.12)
            ax.set(xlabel='Subject-specific curvature bin median', ylabel='Subject median profile MAE (MD units)')
            fig.suptitle(f'Curvature dependence: {name}', fontweight='normal'); fig.tight_layout(rect=(0, 0, 1, .92))
            save_publication_figure(fig, S(f'S12_Fig2B_{short}_vs_O3_curvature')); plt.show(); plt.close(fig)
            fig_row('1.2', f'Curvature dependence {name}', 'Fig 2B', f'S12_Fig2B_{short}_vs_O3_curvature', [curve_p])
    rows = []
    for slug in NAMES:
        for metric in ['profile_r', 'profile_snmae_pct', 'curvature_mae_spearman']:
            v = data.loc[data.comparison.eq(slug) & data.metric.eq(metric), 'subject_median'].dropna()
            rows += [{'quantity': f'{slug} {metric} median across subjects', 'value': v.median(), 'source': metrics_p.name},
                     {'quantity': f'{slug} {metric} n subjects', 'value': len(v), 'source': metrics_p.name}]
    key_numbers('1.2', rows)   # medians of saved subject-level medians (descriptive summary only)
'''

# ---------------------------------------------------------------- 1.3
C13 = r'''
# 1.3 Readout-time audit — D0165 follow-up map copied from validation_pre_nm/task2/D0165_followup_refine.py::main (figure part).
OUT13 = ROOT/'analysis_results/validation_pre_nm/task2/D0165_followup'
nodes_p, npz_p = OUT13/'D0165_node_changes_and_mask_support.csv', OUT13/'D0165_full_node_depth_data.npz'
summ_p = ROOT/'analysis_results/validation_pre_nm/task2/five_subject_summary.csv'
if used(nodes_p, npz_p, summ_p):
    FS = FSAVERAGE4_SURF
    nodes = pd.read_csv(nodes_p)
    with np.load(npz_p) as z: valid = z['original_valid']
    values = np.column_stack([nodes[f'{name}_new_minus_old'] for name in ['outer_20_35', 'inner_65_80', 'contrast_outer_minus_inner']])
    limit = np.nanquantile(abs(values[valid]), .99)*1000
    fig = plt.figure(figsize=(12, 8.5))
    for row, label in enumerate(['Outer 20–35%', 'Inner 65–80%', 'H1 outer − inner']):
        for col, (hemi, view) in enumerate([('lh','lateral'), ('lh','medial'), ('rh','medial'), ('rh','lateral')]):
            mesh = nib.freesurfer.read_geometry(FS/f'{hemi}.inflated'); bg = nib.freesurfer.read_morph_data(FS/f'{hemi}.sulc'); sel = nodes.hemisphere.eq(hemi)
            stat = np.full(len(mesh[0]), np.nan); stat[nodes.loc[sel, 'ico_node_id'].to_numpy(int)] = values[sel, row]*1000
            ax = fig.add_subplot(3, 4, row*4+col+1, projection='3d')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                plot_surf_stat_map(mesh, stat, bg_map=bg, hemi='left' if hemi == 'lh' else 'right', view=view, axes=ax, figure=fig, cmap='RdBu_r',
                                   vmin=-limit, vmax=limit, colorbar=False, symmetric_cbar=True, title=f'{label}\n{hemi} {view}', title_font_size=8)
    fig.subplots_adjust(left=.01, right=.92, bottom=.02, top=.92, wspace=.03, hspace=.12)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap='RdBu_r'), cax=fig.add_axes([.94, .2, .015, .6]))
    cb.set_label('New − old MD (10⁻³ mm²/s)\nColor clipped at 99th percentile', fontsize=9)
    fig.suptitle('D0165 · fixed original valid ico4 nodes · no statistical threshold', y=.99, fontsize=11)
    stem = 'S13_NEW-PRE-NM-task2_D0165_band_changes'
    fig.savefig(S(stem).with_suffix('.png'), dpi=300, bbox_inches='tight'); fig.savefig(S(stem).with_suffix('.svg'), bbox_inches='tight'); plt.show(); plt.close(fig)
    fig_row('1.3', 'D0165 band changes', 'NEW (PRE-NM task 2)', stem, [nodes_p, npz_p])
    s = pd.read_csv(summ_p)
    key_numbers('1.3', [r for _, x in s.iterrows() for r in (
        {'quantity': f'{x.subject_id} max median |ΔMD|/SD', 'value': x.max_median_absolute_change_over_SD, 'source': summ_p.name},
        {'quantity': f'{x.subject_id} min node-wise r', 'value': x.min_nodewise_pearson_r, 'source': summ_p.name},
        {'quantity': f'{x.subject_id} failed depths', 'value': x.failed_depth_count, 'source': summ_p.name})])
'''

# ---------------------------------------------------------------- 2.1
C21 = r'''
# 2.1 — Figure 4A copied from figure4/scripts/plot_ico5_formal_a_with_relative_mae.py; Figure 4B copied from
# figure4/scripts/plot_ico5_formal_b.py (draw_real_and_null / draw_residual). Output paths changed.
real_p = F4/'real/cohort/figure4A_formal_dissimilarity_and_relative_mae.csv'
group_p = F4/'acquisition_null_fwhm0_seedfix/cohort/figure4B_acquisition_group_summary.csv'
auc_p = F4/'acquisition_null_fwhm0_seedfix/cohort/figure4B_local_excess_auc_group_summary.csv'
if used(real_p, group_p, auc_p):
    combined = pd.read_csv(real_p).sort_values('distance_bin_index')
    x = combined['distance_bin_index'].to_numpy(dtype=float)*2 + 1
    fig, axis = plt.subplots(figsize=(FIGURE_WIDTH_IN/2, 2.9), constrained_layout=True)
    axis.plot(x, combined['profile_dissimilarity_median'], color=PALETTE['blue'], linewidth=1.6, marker='o', markersize=3)
    axis.fill_between(x, combined['profile_dissimilarity_q25'], combined['profile_dissimilarity_q75'], color=PALETTE['blue'], alpha=.12, linewidth=0)
    axis.set(xlabel='White-surface geodesic distance (mm)', ylabel='Profile-shape dissimilarity (1 − r)', xlim=(0, 30), xticks=np.arange(0, 31, 5))
    style_axes(axis, grid=True)
    save_publication_figure(fig, S('S21_Fig4A_dissimilarity')); plt.show(); plt.close(fig)
    fig_row('2.1', 'Profile dissimilarity by distance', 'Fig 4A', 'S21_Fig4A_dissimilarity', [real_p])

    group = pd.read_csv(group_p)
    table = group.loc[group.n_realizations.eq(int(group.n_realizations.max()))].sort_values('distance_bin_index')
    x = table.distance_bin_index.to_numpy(dtype=float)*2 + 1
    def draw_real_and_null(axis):
        axis.plot(x, table.real_dissimilarity_median, color=PALETTE['red'], linewidth=1.8, linestyle='-', marker='o', markevery=2, label='Real')
        axis.fill_between(x, table.real_dissimilarity_q25, table.real_dissimilarity_q75, color=PALETTE['red'], alpha=.12, linewidth=0)
        axis.plot(x, table.null_dissimilarity_median, color=PALETTE['blue'], linewidth=1.6, linestyle='--', marker='s', markevery=2, label='Null model')
        axis.fill_between(x, table.null_dissimilarity_q25, table.null_dissimilarity_q75, color=PALETTE['blue'], alpha=.12, linewidth=0)
        axis.set(xlabel='White-surface geodesic distance (mm)', ylabel='Profile-shape dissimilarity (1 − r)')
        axis.legend(frameon=False, loc='lower right'); style_axes(axis)
    def draw_residual(axis):
        axis.plot(x, table.real_minus_null_local_excess_median, **DERIVED_STYLE, gid='derived_result_line')
        axis.fill_between(x, table.real_minus_null_local_excess_q25, table.real_minus_null_local_excess_q75, **DERIVED_BAND, gid='derived_result_band')
        axis.axhline(0, color='#777777', linewidth=.8, linestyle='--')
        axis.set(xlabel='White-surface geodesic distance (mm)', ylabel='Residual local-excess similarity\n$L_{real}(d)-L_{null}(d)$')
        style_axes(axis)
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 3.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=.34)
    draw_real_and_null(fig.add_subplot(grid[0, 0])); draw_residual(fig.add_subplot(grid[0, 1]))
    save_publication_figure(fig, S('S21_Fig4B_distance_null')); plt.show(); plt.close(fig)
    fig_row('2.1', 'Real versus acquisition/sampling null and residual local excess', 'Fig 4B', 'S21_Fig4B_distance_null', [group_p])

    b0 = table.loc[table.distance_bin_index.eq(0)].iloc[0]
    a = pd.read_csv(auc_p).iloc[0]
    rows = [{'quantity': '0–2 mm residual local excess (median)', 'value': b0.real_minus_null_local_excess_median, 'source': group_p.name},
            {'quantity': '0–2 mm residual local excess q25', 'value': b0.real_minus_null_local_excess_q25, 'source': group_p.name},
            {'quantity': '0–2 mm residual local excess q75', 'value': b0.real_minus_null_local_excess_q75, 'source': group_p.name},
            {'quantity': 'AUC 0–10 mm median', 'value': a.auc_residual_local_excess_0_10_mm_median, 'source': auc_p.name},
            {'quantity': 'AUC 0–10 mm bootstrap CI low', 'value': a.auc_residual_local_excess_0_10_mm_bootstrap_ci_low, 'source': auc_p.name},
            {'quantity': 'AUC 0–10 mm bootstrap CI high', 'value': a.auc_residual_local_excess_0_10_mm_bootstrap_ci_high, 'source': auc_p.name},
            {'quantity': 'n subjects', 'value': a.n_subjects, 'source': auc_p.name}]
    rows += [{'quantity': f'{c}', 'value': table.iloc[0][c], 'source': group_p.name} for c in table.columns if 'ci' in c.lower() and 'local_excess' in c]
    key_numbers('2.1', rows, {'0–2 mm residual local excess (median)': (0.0691, 4)})
    display(Markdown('The brief lists 0.0691 [0.0673, 0.0713] for 0–2 mm; any bootstrap-CI columns present in the group summary are listed above.'))
'''

# ---------------------------------------------------------------- 2.2
C22 = r'''
# 2.2 — copied from figure4/scripts/summarize_ico5_formal_c.py::plot_cached (output path changed).
fits_p = F4/'correlation_length/cohort/figure4C_correlation_length_fits.csv'
full_p = F4/'correlation_length/cohort/figure4C_full_fit_summary.csv'
rel_p = F4/'correlation_length/cohort/figure4C_fixed_split_reliability.csv'
if used(fits_p, full_p, rel_p):
    fits = pd.read_csv(fits_p)
    full = fits.loc[fits.fit_scope.eq('full') & fits.fit_acceptable].copy()
    paired = fits.loc[fits.fit_scope.isin(['fixed_half_1', 'fixed_half_2']) & fits.fit_acceptable].pivot(index='subject_id', columns='fit_scope', values='lambda_mm').dropna()
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 3.35))
    grid = fig.add_gridspec(1, 2, width_ratios=[.8, 1.4], wspace=.36)
    ax = fig.add_subplot(grid[0, 0])
    values = full.lambda_mm.to_numpy(dtype=float); values = values[np.isfinite(values)]
    bw_method = lambda kde: kde.scotts_factor()*VIOLIN_STYLE['bw_adjust']
    violin = ax.violinplot([values], positions=[0], widths=VIOLIN_STYLE['width'], showextrema=False, showmedians=False, bw_method=bw_method)
    violin_edge = '#233E68'
    for body in violin['bodies']:
        body.set_gid('subject_violin'); body.set_alpha(None)
        body.set_facecolor(mcolors.to_rgba(PALETTE['blue'], alpha=.42)); body.set_edgecolor(mcolors.to_rgba(violin_edge, alpha=1)); body.set_linewidths([1.1])
    q25, median, q75 = np.quantile(values, [.25, .5, .75])
    ax.vlines(0, q25, q75, color=violin_edge, linewidth=.8, zorder=3)
    ax.hlines([q25, q75], -.055, .055, color=violin_edge, linewidth=.9, zorder=4)
    ax.hlines(median, -.085, .085, color=violin_edge, linewidth=1.3, zorder=4)
    ax.set(xlim=(-.5, .5), xticks=[0], xticklabels=['Full-data fit'], ylabel='Correlation length, λ (mm)'); style_axes(ax)
    ax = fig.add_subplot(grid[0, 1])
    ax.scatter(paired.fixed_half_1, paired.fixed_half_2, s=9, color=PALETTE['blue'], alpha=.55, linewidth=0)
    low = float(min(paired.min().min(), 0)); high = float(paired.max().max()); padding = .04*(high - low)
    ax.plot([low, high], [low, high], color=PALETTE['reference'], linewidth=.9, linestyle='--')
    ax.set(xlim=(low-padding, high+padding), ylim=(low-padding, high+padding), xlabel='Half 1 λ (mm)', ylabel='Half 2 λ (mm)'); style_axes(ax)
    save_publication_figure(fig, S('S22_Fig4C_correlation_length')); plt.show(); plt.close(fig)
    fig_row('2.2', 'Correlation length and split-half reliability', 'Fig 4C', 'S22_Fig4C_correlation_length', [fits_p])
    f = pd.read_csv(full_p).iloc[0]; r = pd.read_csv(rel_p).iloc[0]
    key_numbers('2.2', [{'quantity': 'lambda median (mm)', 'value': f.lambda_median_mm, 'source': full_p.name},
                        {'quantity': 'lambda q25 (mm)', 'value': f.lambda_q25_mm, 'source': full_p.name},
                        {'quantity': 'lambda q75 (mm)', 'value': f.lambda_q75_mm, 'source': full_p.name},
                        {'quantity': 'fit R² median', 'value': f.r2_median, 'source': full_p.name},
                        {'quantity': 'split-half ICC(2,1)', 'value': r.icc_two_way_single, 'source': rel_p.name},
                        {'quantity': 'split-half Pearson r', 'value': r.pearson_r, 'source': rel_p.name},
                        {'quantity': 'n paired acceptable', 'value': r.n_paired_acceptable, 'source': rel_p.name}],
                {'lambda median (mm)': (2.86, 2), 'split-half ICC(2,1)': (0.887, 3)})
'''

# ---------------------------------------------------------------- 2.3
C23 = r'''
# 2.3 — copied from figure4/scripts/summarize_boundary_matched_effect.py::plot_cached (output path changed).
bgroup_p = F4/'boundary_matched/formal/cohort/figure4D_group_summary.csv'
b010_p = F4/'boundary_matched/formal/cohort/figure4D_0_10_group_summary.csv'
if used(bgroup_p, b010_p):
    group = pd.read_csv(bgroup_p)
    x = group['distance_bin_index'].to_numpy(float)*2 + 1
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 3.1))
    ax.axhline(0, color=PALETTE['reference'], linewidth=0.9, linestyle='--')
    ax.plot(x, group['delta_d_median'], color=PALETTE['blue'], marker='o', markersize=3, linewidth=1.6)
    ax.fill_between(x, group['delta_d_q25'], group['delta_d_q75'], color=PALETTE['blue'], alpha=.12, linewidth=0)
    ax.set(xlabel='White-surface geodesic distance (mm)', ylabel='Matched Δ profile dissimilarity\n(across − within)', xlim=(0, 10), xticks=np.arange(0, 11, 2))
    style_axes(ax, grid=True); fig.subplots_adjust(left=0.14, right=0.98, bottom=0.20, top=0.98)
    save_publication_figure(fig, S('S23_Fig4D_dk_boundary')); plt.show(); plt.close(fig)
    fig_row('2.3', 'Matched DK boundary effect', 'Fig 4D', 'S23_Fig4D_dk_boundary', [bgroup_p])
    b = pd.read_csv(b010_p).iloc[0]
    key_numbers('2.3', [{'quantity': 'mean ΔD 0–10 mm, median across subjects', 'value': b.median_mean_delta_d_0_10, 'source': b010_p.name},
                        {'quantity': 'bootstrap CI low', 'value': b.bootstrap_ci95_low, 'source': b010_p.name},
                        {'quantity': 'bootstrap CI high', 'value': b.bootstrap_ci95_high, 'source': b010_p.name},
                        {'quantity': 'fraction of subjects with positive ΔD', 'value': b.positive_subject_fraction, 'source': b010_p.name},
                        {'quantity': 'n subjects', 'value': b.n_subjects, 'source': b010_p.name}])
'''

# ---------------------------------------------------------------- 3.1
C31 = r'''
# 3.1 — Figure 3 panels copied from figure3/computation/figure3_panel_a_plot.py (draw_whole_cortex, style_profile_axis,
# profile_limits) and figure3/computation/compute_fixed_component_tracking.py (plot_loadings, plot_raw_component_maps,
# render_surface, map_scale, plot_thickness_associations, violin_with_ci, plot_tracking_metrics). Output paths changed.
# PC2 orientation: see the open-checks note at the top (positive = outer > inner per A1 README); no sign changes here.
T3 = F3/'tables'
whole_p, load_p, var_p = T3/'figure3A_whole_cortex_group_profile.csv', T3/'figure3B_pca_loadings.csv', T3/'figure3B_pca_explained_variance.csv'
thick_subj_p, thick_sum_p = F3/'pc1_pc2_thickness/subject_thickness_pc1_pc2_correlations.csv', F3/'pc1_pc2_thickness/component_correlation_summary.csv'
ret_subj_p, ret_sum_p = T3/'figure3D_fixed_component_subject_retention.csv', T3/'figure3D_fixed_component_retention_summary.csv'
SURFACE_CMAP3 = plt.colormaps['RdBu_r'].copy(); SURFACE_CMAP3.set_bad(PALETTE['missing'])

def save3(fig, stem):
    finalize_figure(fig)
    for ext in ('png', 'svg'): fig.savefig(S(stem).with_suffix('.'+ext), dpi=300, bbox_inches='tight', facecolor='white')
    plt.show(); plt.close(fig)

def profile_limits(curves):
    low = min(float(np.min(x[:, 1]-x[:, 2])) for x in curves); high = max(float(np.max(x[:, 1]+x[:, 2])) for x in curves)
    span = high - low
    return low-.04*span, high+.08*span

def style_profile_axis(ax, ylim, title):
    ax.set(xlim=(0, 1), ylim=ylim, xlabel='Normalized depth (0 pial → 1 white)', ylabel='MD (original image units)')
    ax.set_title(title, loc='left', fontweight='bold')
    ax.xaxis.set_major_locator(FixedLocator(np.linspace(0, 1, 6)))
    formatter = ScalarFormatter(useMathText=False); formatter.set_powerlimits((0, 0)); ax.yaxis.set_major_formatter(formatter)

def draw_whole_cortex(group):
    values = group[['normalized_depth', 'mean_md', 'sd_md', 'n_subjects']].to_numpy(float)
    fig, ax = plt.subplots(figsize=(5.7, 3.15)); x, mean, sd, _ = values.T
    ax.plot(x, mean, color=PALETTE['blue'], lw=1.9, marker='o', markevery=4)
    ax.fill_between(x, mean-sd, mean+sd, color=PALETTE['blue'], alpha=.12)
    style_profile_axis(ax, profile_limits([values]), 'Whole-cortex MD–depth profile')
    return fig

def render_surface(ax, fsaverage, hemi, view, values, vmax, title):
    mesh = fsio.read_geometry(fsaverage/'surf'/f'{hemi}.inflated'); curv = fsio.read_morph_data(fsaverage/'surf'/f'{hemi}.curv')
    plot_surf_stat_map(mesh, values, hemi='left' if hemi == 'lh' else 'right', view=view, bg_map=curv, bg_on_data=False, cmap=SURFACE_CMAP3,
                       symmetric_cbar=True, vmin=-vmax, vmax=vmax, colorbar=False, axes=ax, figure=ax.figure, engine='matplotlib', title=title)
    for collection in ax.collections: collection.set_rasterized(True)

def map_scale(arrays):
    values = np.concatenate([np.abs(np.asarray(x)[np.isfinite(x)]) for x in arrays])
    return float(np.percentile(values, 98))

if used(whole_p, load_p, var_p):
    apply_semantic_style()
    save3(draw_whole_cortex(pd.read_csv(whole_p)), 'S31_Fig3A_whole_cortex_profile')
    fig_row('3.1', 'Whole-cortex MD-depth profile', 'Fig 3A', 'S31_Fig3A_whole_cortex_profile', [whole_p])

    loadings, variance = pd.read_csv(load_p), pd.read_csv(var_p)
    colors = (PALETTE['blue'], PALETTE['orange']); markers = ('o', 's')
    fig, ax = plt.subplots(figsize=(5.7, 3.15))
    for index in range(2):
        ax.plot(loadings.normalized_depth, loadings[f'PC{index+1}'], color=colors[index], linestyle='-', marker=markers[index], markevery=4, linewidth=2.6, label=f'PC{index+1}')
    ax.axhline(0, color='#777777', linewidth=.8)
    ax.set(xlim=(0, 1), xlabel='Normalized depth (0 pial → 1 white)', ylabel='Loading', title='Main cortical-depth shape components')
    ax.legend(loc='center left', bbox_to_anchor=(1.015, .5), frameon=True, facecolor='white', edgecolor='#C7C7C7', framealpha=.97,
              fancybox=False, borderpad=.55, labelspacing=.5, handlelength=2.4, handletextpad=.65)
    fig.subplots_adjust(right=.78); save3(fig, 'S31_Fig3B_pc_loadings')
    fig_row('3.1', 'PC1/PC2 depth loadings', 'Fig 3B', 'S31_Fig3B_pc_loadings', [load_p])

    shown = variance.loc[variance.component.between(1, 5)].copy()
    bar_colors = [PALETTE['blue'], PALETTE['orange'], PALETTE['light_blue'], '#C8B6D9', '#B8B8B8']
    fig, ax = plt.subplots(figsize=(5.7, 3.15))
    ax.bar(shown.component, shown.explained_variance_ratio, color=bar_colors, width=.68)
    ax.set(xlabel='Principal component', ylabel='Explained variance ratio', xticks=shown.component, title='Profile-shape variance explained')
    ax.set_ylim(0, float(shown.explained_variance_ratio.max())*1.12); save3(fig, 'S31_Fig3B_explained_variance')
    fig_row('3.1', 'Explained variance', 'Fig 3B', 'S31_Fig3B_explained_variance', [var_p])

    maps = {(k, h): nib.load(F3/'surface_maps'/f'{h}.figure3_PC{k+1}_raw_fixed_mean.mgh').get_fdata().reshape(-1) for k in range(2) for h in ('lh', 'rh')}
    scales = {f'PC{k+1}': map_scale([maps[k, h] for h in ('lh', 'rh')]) for k in range(2)}
    fig = plt.figure(figsize=(7.09, 4.5)); grid = fig.add_gridspec(2, 5, width_ratios=(1, 1, 1, 1, .075), wspace=.03, hspace=.16)
    views = (('lh', 'lateral'), ('lh', 'medial'), ('rh', 'lateral'), ('rh', 'medial'))
    for row in range(2):
        vmax = scales[f'PC{row+1}']
        for col, (hemi, view) in enumerate(views):
            ax = fig.add_subplot(grid[row, col], projection='3d')
            render_surface(ax, FSAVERAGE, hemi, view, maps[row, hemi], vmax, f'{hemi.upper()} {view}' if row == 0 else '')
            if col == 0: ax.text2D(-.12, .5, f'PC{row+1}', transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=9)
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=heatmap_norm('signed', vmax=vmax), cmap=SURFACE_CMAP3), cax=fig.add_subplot(grid[row, 4]))
        bar.set_label(f'PC{row+1} score (MD units)')
    fig.suptitle('PC1 and PC2 group cortical score maps', fontweight='bold'); save3(fig, 'S31_Fig3B_pc_score_maps')
    fig_row('3.1', 'PC1/PC2 group score maps', 'Fig 3B', 'S31_Fig3B_pc_score_maps', [F3/'surface_maps'])

if used(thick_subj_p, thick_sum_p):
    subjects, summary = pd.read_csv(thick_subj_p), pd.read_csv(thick_sum_p)
    fig, ax = plt.subplots(figsize=(5.7, 3.2)); colors = (PALETTE['blue'], PALETTE['orange']); fills = (PALETTE['pale_blue'], '#FDE3D6'); outline = PALETTE['reference']
    for position, (component, column) in enumerate((('PC1', 'rho_thickness_pc1'), ('PC2', 'rho_thickness_pc2'))):
        subject_violin(ax, subjects[column].to_numpy(float), position=position, color=colors[position], single_group=False, showfliers=True, width=.42,
                       fill_color=fills[position], edge_color=outline, alpha=1, box_facecolor=fills[position], box_edgecolor=outline)
        row = summary.loc[summary.component.eq(component)].iloc[0]
        ax.errorbar(position, row.median_rho, yerr=[[row.median_rho-row.median_rho_ci95_lower], [row.median_rho_ci95_upper-row.median_rho]],
                    fmt='D', color=colors[position], markeredgecolor='white', markersize=5, capsize=3, linewidth=1.3, zorder=5)
    ax.axhline(0, color='#777777', linestyle='--', linewidth=.8)
    ax.set(xticks=[0, 1], xticklabels=['PC1', 'PC2'], ylabel='Within-subject spatial Spearman ρ', title='Thickness association of fixed profile-shape scores', xlim=(-.5, 1.5))
    save3(fig, 'S31_Fig3C_pc_thickness')
    fig_row('3.1', 'PC-thickness association', 'Fig 3C', 'S31_Fig3C_pc_thickness', [thick_subj_p, thick_sum_p])

if used(ret_subj_p, ret_sum_p):
    rtable, rsummary = pd.read_csv(ret_subj_p), pd.read_csv(ret_sum_p)
    def violin_with_ci(ax, table, summary, metric, ylabel, reference=None):
        colors = (PALETTE['blue'], PALETTE['orange'])
        for position, component in enumerate(('PC1', 'PC2')):
            subject_violin(ax, table.loc[table.component.eq(component), metric].to_numpy(float), position=position, color=colors[position], single_group=False, showfliers=True)
            row = summary.loc[summary.component.eq(component) & summary.metric.eq(metric)].iloc[0]
            ax.errorbar(position, row['median'], yerr=[[row['median']-row.ci95_lower], [row.ci95_upper-row['median']]],
                        fmt='D', color=colors[position], markeredgecolor='white', markersize=5, capsize=3, linewidth=1.3, zorder=5)
        if reference is not None: ax.axhline(reference, color='#777777', linestyle='--', linewidth=.8)
        ax.set(xticks=[0, 1], xticklabels=['PC1', 'PC2'], ylabel=ylabel, xlim=(-.5, 1.5))
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.2))
    violin_with_ci(axes[0], rtable, rsummary, 'spatial_correlation_raw_adjusted', 'Raw–adjusted spatial correlation', reference=1)
    violin_with_ci(axes[1], rtable, rsummary, 'adjusted_to_raw_sd_ratio', 'Adjusted / raw spatial SD', reference=1)
    axes[0].set_title('Spatial pattern retention'); axes[1].set_title('Score amplitude retention')
    fig.suptitle('Fixed original PCA components after thickness adjustment'); fig.tight_layout(rect=(0, 0, 1, .93))
    save3(fig, 'S31_Fig3D_component_retention')
    fig_row('3.1', 'Component retention after thickness adjustment', 'Fig 3D', 'S31_Fig3D_component_retention', [ret_subj_p, ret_sum_p])

if var_p.exists():
    v = pd.read_csv(var_p)
    rows = [{'quantity': f'PC{int(r.component)} explained variance ratio', 'value': r.explained_variance_ratio, 'source': var_p.name} for r in v.head(4).itertuples()]
    rows += [{'quantity': 'PC1–PC3 cumulative', 'value': v.cumulative_explained_variance.iloc[2], 'source': var_p.name}]
    if thick_sum_p.exists():
        ts = pd.read_csv(thick_sum_p)
        rows += [{'quantity': f'{r.component} median ρ with thickness', 'value': r.median_rho, 'source': thick_sum_p.name} for r in ts.itertuples()]
    if ret_sum_p.exists():
        rs = pd.read_csv(ret_sum_p)
        rows += [{'quantity': f'{r.component} {r.metric} median', 'value': r.median, 'source': ret_sum_p.name} for r in rs.itertuples()]
    key_numbers('3.1', rows)
'''

# ---------------------------------------------------------------- 5.1 / 5.2 / 5.3
C51 = r'''
# 5.1 key numbers (A1 age-band T by PC). PC2 orientation: positive = outer > inner (A1 README); no sign changes.
a1_p = NPC/'aging_T/a1_ageband_point_estimates.csv'
if used(a1_p):
    a1 = pd.read_csv(a1_p)
    key_numbers('5.1', [{'quantity': f'PC{r.pc} {r.age_band} mean T', 'value': r.mean_T, 'source': a1_p.name} for r in a1.itertuples()])
    pc1 = a1[a1.pc.eq(1)].mean_T.round(2).tolist()
    if pc1[-3:] != [0.07, 0.20, 0.39]:
        issues.append(f'5.1: PC1 mean T by age band reads {pc1}; brief lists 0.07 → 0.20 → 0.39 (older bands)')
'''

C52 = r'''
# 5.2 — M01u (pre-PCA) Figure 6C plots, copied from figure6_modeling/fig6c_bootstrap.py (summarize: band-summary figure;
# node_figure / surface_panel) and figure6_modeling/task6.py::draw_t_maps. Inputs are the saved CSVs; output paths changed.
band_p = F6/'fig6c_bootstrap/band_summary.csv'
noise_p = F6/'fig6c_bootstrap/node_noise_floor.csv'
tmap_p = F6/'task6_r7/t_layer/fig6c_band_mean_t_older_cn.csv'
SURF = FSAVERAGE4_SURF
DEPTH_BANDS = ('outer', 'middle', 'inner')

def surface_panel(fig, position, hemi, view, values, metadata, vmax, cmap, title, sequential=False):
    from nilearn import plotting
    import nibabel.freesurfer as fs
    mesh = str(SURF/f'{hemi}.inflated'); sulc = fs.read_morph_data(SURF/f'{hemi}.sulc')
    data = np.full(len(sulc), np.nan); mask = metadata.hemisphere.eq(hemi).to_numpy()
    data[metadata.loc[mask, 'ico_node_id'].to_numpy(int)] = values[mask]
    if sequential: data = np.where(np.isfinite(data), data + 1e-6, np.nan)
    ax = fig.add_subplot(*position, projection='3d')
    plotting.plot_surf_stat_map(mesh, np.nan_to_num(data), hemi='left' if hemi == 'lh' else 'right', view=view, bg_map=sulc, cmap=cmap, vmax=vmax,
                                **({'vmin': 0., 'symmetric_cbar': False, 'threshold': 1e-9} if sequential else {'threshold': 1e-9}),
                                colorbar=False, axes=ax, figure=fig)
    ax.set_title(title, fontsize=7, loc='left' if '\n' in title and not title.startswith('\n') else 'center')

def node_figure(stem, panels, metadata):
    views = [('lh', 'lateral'), ('lh', 'medial'), ('rh', 'lateral'), ('rh', 'medial')]
    fig = plt.figure(figsize=(12, 2.6*len(panels)))
    for i, (title, values, vmax, cmap, *rest) in enumerate(panels):
        vmin = rest[0] if rest else -vmax
        for j, (hemi, view) in enumerate(views):
            surface_panel(fig, (len(panels), 4, i*4 + j + 1), hemi, view, values, metadata, vmax, cmap,
                          f'{title}\n{hemi} {view}' if j == 0 else f'\n{hemi} {view}', sequential=bool(rest))
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax)), ax=fig.axes[-4:], shrink=.6, pad=.01)
    fig.savefig(S(stem).with_suffix('.png'), dpi=300); fig.savefig(S(stem).with_suffix('.svg'))
    plt.show(); plt.close(fig)

if used(band_p):
    bands_df = pd.read_csv(band_p)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    order = list(DEPTH_BANDS) + ['all']
    for k, name in enumerate(('M01u', 'M01')):
        g = bands_df[bands_df.quantity.eq(name)].set_index('band').loc[order]
        xs = np.arange(len(order)) + (k - .5)*.3
        axes[0].errorbar(xs, g.estimate, [g.estimate - g.ci_low, g.ci_high - g.estimate], fmt='o', capsize=3, label=name)
    axes[0].axhline(0, color='.5', lw=.8)
    axes[0].set(xticks=range(len(order)), xticklabels=order, ylabel='mean T, older CN (95% CI)', title='T layer by depth band\n(two-sample bootstrap: young and older resampled)')
    axes[0].legend()
    g = bands_df[bands_df.quantity.eq('age_slope')].set_index('band').loc[order]
    pct = lambda v: 100*(np.exp(v) - 1)   # unit conversion (log slope → % per decade), as in the original
    axes[1].errorbar(range(len(order)), pct(g.estimate), [pct(g.estimate) - pct(g.ci_low), pct(g.ci_high) - pct(g.estimate)], fmt='o', capsize=3, color='C2')
    axes[1].axhline(0, color='.5', lw=.8)
    axes[1].set(xticks=range(len(order)), xticklabels=order, ylabel='MD change per decade, % (95% CI)', title='Z-layer age slope in older CN\n(M01u type, 5 mm; participant bootstrap)')
    fig.savefig(S('S52_Fig6C_band_summary').with_suffix('.png'), dpi=300); fig.savefig(S('S52_Fig6C_band_summary').with_suffix('.svg')); plt.show(); plt.close(fig)
    fig_row('5.2', 'M01u band summary (pre-PCA)', 'Fig 6C', 'S52_Fig6C_band_summary', [band_p])
    key_numbers('5.2', [{'quantity': f'{r.quantity} {r.band} estimate [{r.ci_low:.3f}, {r.ci_high:.3f}]', 'value': r.estimate, 'source': band_p.name} for r in bands_df.itertuples()])

if used(noise_p):
    nodes = pd.read_csv(noise_p)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        panels = []
        for bname in DEPTH_BANDS:
            est, sd = nodes[f'M01u_{bname}_estimate'].to_numpy(), nodes[f'M01u_{bname}_bootstrap_sd'].to_numpy()
            panels += [(f'{bname}: node mean T', est, np.nanquantile(np.abs(est), .98), 'coolwarm'),
                       (f'{bname}: bootstrap SD (noise floor)', sd, np.nanquantile(sd, .98), 'viridis'),
                       (f'{bname}: mean / SD', est/sd, 3., 'coolwarm')]
        node_figure('S52_Fig6C_node_maps', panels, nodes)
    fig_row('5.2', 'M01u node T, noise floor and ratio (pre-PCA)', 'Fig 6C', 'S52_Fig6C_node_maps', [noise_p])

if used(tmap_p):
    tm = pd.read_csv(tmap_p)
    BANDS = list(DEPTH_BANDS) + ['all']
    maps = {m: {b: tm[f'mean_t_{m}_{b}'].to_numpy() for b in BANDS} for m in ('M01u', 'M01')}
    coordinates = {h: fsio.read_geometry(SURF/f'{h}.white')[0] for h in ('lh', 'rh')}
    panels = [('M01u', maps['M01u']), ('M01', maps['M01']), ('M01 − M01u', {b: maps['M01'][b] - maps['M01u'][b] for b in BANDS})]
    fig, axes = plt.subplots(len(BANDS), 6, figsize=(18, 10.5), constrained_layout=True)
    limit = np.nanquantile(np.abs(np.concatenate([np.r_[maps['M01u'][b], maps['M01'][b]] for b in BANDS])), .98)
    dlimit = max(np.nanquantile(np.abs(np.concatenate([panels[2][1][b] for b in BANDS])), .98), 1e-6)
    for i, band in enumerate(BANDS):
        for j, (title, values) in enumerate(panels):
            lim = dlimit if j == 2 else limit
            for k, (hemi, vertices) in enumerate(coordinates.items()):
                ax = axes[i, 2*j + k]; ax.scatter(vertices[:, 1], vertices[:, 2], color='0.88', s=2)
                mask = tm.hemisphere.eq(hemi).to_numpy(); xyz = vertices[tm.loc[mask, 'ico_node_id'].to_numpy(int)]
                art = ax.scatter(xyz[:, 1], xyz[:, 2], c=values[band][mask], cmap='coolwarm', vmin=-lim, vmax=lim, s=6)
                ax.set(title=f'{band} | {title} | {hemi}', aspect='equal'); ax.axis('off')
            if i == len(BANDS) - 1:
                fig.colorbar(art, ax=axes[:, 2*j:2*j + 2], location='bottom', shrink=.6, label='mean T, older CN' if j < 2 else 'difference in mean T')
    fig.suptitle('Fig 6C: depth-band mean T in older CN (young reference, 5 mm)')
    fig.savefig(S('S52_Fig6C_band_mean_T_maps').with_suffix('.png'), dpi=300); fig.savefig(S('S52_Fig6C_band_mean_T_maps').with_suffix('.svg')); plt.show(); plt.close(fig)
    fig_row('5.2', 'M01u/M01 band mean T maps (pre-PCA)', 'Fig 6C', 'S52_Fig6C_band_mean_T_maps', [tmap_p])
'''

C53 = r'''
# 5.3 key numbers: A8 55→75 change read from the saved trajectory (difference of two saved rows; units as stored).
# PC2 orientation: positive = outer > inner (A1 README); no sign changes.
a8_p = NPC/'aging_T/a8_whole_cortex_trajectory_point.csv'
if used(a8_p):
    a8 = pd.read_csv(a8_p).set_index('age')
    # No original plotting code exists for A8; simple line plot of the saved trajectory (values as stored, no sign change).
    fig, axes = plt.subplots(1, 3, figsize=(FIGURE_WIDTH_IN, 2.6), constrained_layout=True)
    for ax, pc, c in zip(axes, ['PC1', 'PC2', 'PC3'], [PALETTE['blue'], PALETTE['orange'], PALETTE['light_blue']]):
        ax.plot(a8.index, a8[pc], color=c, linewidth=1.8)
        ax.axvspan(55, 75, color='#999999', alpha=.12, linewidth=0)
        ax.set(title=pc, xlabel='Age (years)'); style_axes(ax)
    axes[0].set_ylabel('Z2 mean function (stored units)')
    fig.suptitle('A8 whole-cortex age trajectories (point estimates; shaded 55–75)')
    save_publication_figure(fig, S('S53_NEW-A8_trajectory')); plt.show(); plt.close(fig)
    fig_row('5.3', 'A8 whole-cortex trajectories', 'NEW (task A8)', 'S53_NEW-A8_trajectory', [a8_p])
    if {55.0, 75.0} <= set(a8.index):
        rows = [{'quantity': f'{pc} trajectory value at 75 − value at 55 (stored units)', 'value': a8.loc[75.0, pc] - a8.loc[55.0, pc], 'source': a8_p.name} for pc in ['PC1', 'PC2', 'PC3']]
        key_numbers('5.3', rows)
        display(Markdown('The brief lists the A8 Δ in T-equivalent units (PC1 +0.347, PC2 +0.217, PC3 +0.171). The trajectory file stores the mean function in its own units, so these differences are not directly comparable and the T-equivalent Δ must be read from the A8 report.'))
        issues.append('5.3: A8 T-equivalent Δ (PC1 +0.347, PC2 +0.217, PC3 +0.171) not found as a stored table; only the raw trajectory is saved.')
'''

# ---------------------------------------------------------------- 6.x
C61 = r'''
cnt_p = NPC/'clinical_Z/prerun_cohort_counts.csv'
if used(cnt_p):
    c = pd.read_csv(cnt_p)
    key_numbers('6.1', [{'quantity': 'cohort G total', 'value': c.G.sum(), 'source': cnt_p.name}, {'quantity': 'cohort C total', 'value': c.C.sum(), 'source': cnt_p.name}]
                + [{'quantity': f'{r.diagnosis_at_scan} G / C', 'value': f'{r.G} / {r.C}', 'source': cnt_p.name} for r in c.itertuples()])
    if c.G.sum() != 177 or c.C.sum() != 217: issues.append(f'6.1: G={c.G.sum()}, C={c.C.sum()}; brief lists G=177, C=217')
'''

C62 = r'''
# 6.2 primary tests: p values shown only for the three preregistered primary tests (P1a, P1b, P2), with Holm.
prim_p = NPC/'clinical_Z/primary_results.csv'
if used(prim_p):
    pr = pd.read_csv(prim_p); pr = pr[pr.analysis.eq('primary')]
    lab = {'P1a': 'MCI − CN burden (pp)', 'P1b': 'AD − CN burden (pp)', 'P2': 'Cognition per SD burden'}
    rows = []
    for r in pr.itertuples():
        est, lo, hi = (r.estimate_pp, r.ci_low_pp, r.ci_high_pp) if r.test != 'P2' else (r.estimate, r.ci_low, r.ci_high)
        rows.append({'quantity': lab[r.test], 'value': est, 'ci_low': lo, 'ci_high': hi, 'p_holm': r.p_holm, 'n': r.n, 'source': prim_p.name})
    key_numbers('6.2', rows, {'MCI − CN burden (pp)': (0.043, 3), 'AD − CN burden (pp)': (2.347, 3), 'Cognition per SD burden': (-0.302, 3)})

# Legacy fixed-fold Figure 7 (superseded by R7-B) — copied from figure7/notebooks/figure7_fixed_fold1_analysis.ipynb, cell 8 (panel A).
burden_p = F7OLD/'participant_deviation_burden.csv'
if used(burden_p):
    burden = pd.read_csv(burden_p, dtype={'subject_id': str})
    group_order = ['Normal', 'MCI', 'AD']; group_labels = {'Normal': 'Held-out CN', 'MCI': 'MCI', 'AD': 'AD'}
    group_colors = {'Normal': PALETTE['blue'], 'MCI': PALETTE['orange'], 'AD': PALETTE['red']}
    panel_a = burden[burden.diagnosis_at_scan.isin(group_order)].copy(); rng = np.random.default_rng(20261110)
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    for x, group in enumerate(group_order):
        values = panel_a.loc[panel_a.diagnosis_at_scan.eq(group), 'total_deviation_burden'].to_numpy(float)*100
        jitter = np.linspace(-0.16, 0.16, len(values)) if len(values) > 1 else np.array([0.0]); rng.shuffle(jitter)
        ax.scatter(x + jitter, values, s=20, alpha=.72, color=group_colors[group], edgecolors='white', linewidth=.35, zorder=2)
        q25, med, q75 = np.quantile(values, [.25, .5, .75])
        ax.errorbar(x, med, yerr=[[med - q25], [q75 - med]], fmt='o', color=group_colors[group], mfc='white', mec=group_colors[group], mew=1.9,
                    capsize=4, capthick=2.2, markersize=9, linewidth=2.2, zorder=5)
    ax.set_xticks(range(3), [group_labels[x] for x in group_order]); ax.set_ylabel('Total deviation burden (%)')
    ax.set_title('Diagnostic-group comparison (legacy)'); style_axes(ax); fig.tight_layout()
    save_publication_figure(fig, S('S62_Fig7_legacy_group_comparison')); plt.show(); plt.close(fig)
    fig_row('6.2', 'Legacy fixed-fold group comparison', 'Fig 7', 'S62_Fig7_legacy_group_comparison', [burden_p], placement='supplement')
'''

C65 = r'''
# 6.5 — copied from figure6_modeling/fig7_r7.py::figures (uses node_figure from the 5.2 cell). Output paths changed.
zr = F6/'task6_r7'
z_p, part_p, ex_p, pos_p = zr/'z_layer/z_M01u.npy', F6/'fig7_r7/participant_table.csv', F6/'fig7_r7/fig7a_examples.csv', zr/'t_layer/positions.csv'
if used(z_p, part_p, ex_p, pos_p):
    z = np.load(z_p, mmap_mode='r'); frame = pd.read_csv(part_p, dtype={'subject_id': str}); examples = pd.read_csv(ex_p, dtype={'subject_id': str})
    positions = pd.read_csv(pos_p)
    nodes = positions.loc[positions.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    BAND_DEPTHS = {'outer': range(0, 7), 'middle': range(7, 14), 'inner': range(14, 21)}
    index = {s: i for i, s in enumerate(frame.subject_id)}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        panels = []
        for row in examples.itertuples():
            zi = z[index[row.subject_id]]
            for band, depths in BAND_DEPTHS.items():
                panels.append((f'{row.subject_id} ({row.diagnosis_at_scan}, cognition {row.global_cognition:.2f}) | {band}: mean Z', np.nanmean(zi[:, list(depths)], axis=1), 3., 'coolwarm'))
        node_figure('S65_Fig7A_individual_examples', panels, nodes)
        panels = []
        for group in ('Normal', 'MCI', 'AD'):
            rows = [index[s] for s in frame.loc[frame.cohort_G & frame.diagnosis_at_scan.eq(group), 'subject_id']]
            zg = z[rows]
            for band, depths in BAND_DEPTHS.items():
                frac = np.nanmean(np.where(np.isfinite(zg[:, :, list(depths)]), zg[:, :, list(depths)] > 2, np.nan), axis=(0, 2))
                panels.append((f"{'CN' if group == 'Normal' else group} (n={len(rows)}) | {band}: fraction Z > 2", frac, .25, 'viridis', 0.))
        node_figure('S65_Fig7A_overlap_maps', panels, nodes)
    fig_row('6.5', 'Individual deviation maps', 'Fig 7A', 'S65_Fig7A_individual_examples', [z_p, part_p, ex_p])
    fig_row('6.5', 'Deviation overlap maps', 'Fig 7A', 'S65_Fig7A_overlap_maps', [z_p, part_p])
'''

SECTION_CODE = {'1.1': C11, '1.2': C12, '1.3': C13, '2.1': C21, '2.2': C22, '2.3': C23, '3.1': C31,
                '5.1': C51, '5.2': C52, '5.3': C53, '6.1': C61, '6.2': C62, '6.5': C65}

# ---------------------------------------------------------------- 4.x (PCA-N; read-only)
C41 = r'''
# 4.1 PCA-N model choice. Candidates (figure6_modeling/pca_n.py): C1 = M01u-PCA, slopes and log variance pooled at 5 mm,
# predictive t; C2 = unpooled, predictive t; C3 = C1 location/scale with a normal predictive. ΔMLL < 0 favours C1.
import json
PN = F6/'pca_n'
d_p, mll_p, var_p4 = PN/'young_loo_mll_differences.csv', PN/'young_loo_mll.csv', PN/'variance_explained.csv'
if used(d_p, mll_p):
    dm = pd.read_csv(d_p); display(pd.read_csv(mll_p).head(10))
    lab = {'C2 - C1': 'Unpooled − pooled (C2 − C1)', 'C3 - C1': 'Normal − t predictive (C3 − C1)'}
    key_numbers('4.1', [{'quantity': lab.get(r.comparison, r.comparison), 'value': r.estimate, 'ci_low': r.ci_low, 'ci_high': r.ci_high, 'source': d_p.name} for r in dm.itertuples()],
                {'Unpooled − pooled (C2 − C1)': (-0.039, 3), 'Normal − t predictive (C3 − C1)': (-0.011, 3)})
    meta = json.loads((PN/'run_metadata.json').read_text())
    display(Markdown(f"Selected by MLL: **{meta.get('mll_choice')}**; Z setting **{meta.get('z_setting')}**; top-3 PC variance fraction {meta.get('variance_fraction_top3'):.3f}; n young = {meta.get('n_young')}, n older = {meta.get('n_older')}."))
    # Point + 95% CI, same marker style as the Figure 5 panels.
    with mpl.rc_context(F5_RC):
        fig, ax = plt.subplots(figsize=(5.2, 2.2))
        rows = dm.rename(columns={'estimate': 'est', 'ci_low': 'lo', 'ci_high': 'hi'})
        f5_forest(ax, rows, [lab.get(c, c) for c in dm.comparison], [F5['blue'], F5['orange']], 'Young leave-one-out ΔMLL versus C1', 'ΔMLL (nats per value)')
        save_publication_figure(fig, S('S41_Fig6A-PCA_delta_mll')); plt.show(); plt.close(fig)
    fig_row('4.1', 'PCA-N young LOO ΔMLL', 'Fig 6A (PCA version NEW)', 'S41_Fig6A-PCA_delta_mll', [d_p])
'''

C42 = r'''
# 4.2 Calibration. Young LOO ±2 coverage by candidate × PC, and the selected Z2 setting in older CN by age band × PC (9 strata).
# Target two-sided coverage for ±2 is 95.45%. PC2 orientation: positive = outer > inner (A1 README); no sign changes.
yc_p, oz_p = F6/'pca_n/young_loo_calibration_by_pc.csv', F6/'pca_n/older_z_calibration_by_ageband_pc.csv'
if used(yc_p, oz_p):
    yc, oz = pd.read_csv(yc_p), pd.read_csv(oz_p)
    display(yc); display(oz)
    key_numbers('4.2', [{'quantity': f'young LOO {r.candidate} PC{r.pc} coverage ±2', 'value': r.coverage_pm2, 'source': yc_p.name} for r in yc[yc.candidate.eq('C1')].itertuples()]
                + [{'quantity': f'older Z2 {r.age_band} PC{r.pc} coverage ±2', 'value': r.coverage_pm2, 'calibrated': r.calibrated, 'source': oz_p.name} for r in oz.itertuples()]
                + [{'quantity': 'older Z2 strata calibrated', 'value': f'{int(oz.calibrated.sum())} / {len(oz)}', 'source': oz_p.name}])
    with mpl.rc_context(F5_RC):
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        bands = list(dict.fromkeys(oz.age_band)); cols = {1: F5['blue'], 2: F5['orange'], 3: F5['light_blue']}
        for k, pc in enumerate([1, 2, 3]):
            g = oz[oz.pc.eq(pc)].set_index('age_band').loc[bands]
            ax.plot(np.arange(len(bands)) + (k-1)*.18, 100*g.coverage_pm2, 'o', ms=8, mfc='white', mec=cols[pc], mew=1.6, label=f'PC{pc}')
        ax.axhline(95.45, color=F5['gray'], ls='--', lw=.9)
        ax.set(xticks=range(len(bands)), xticklabels=bands, xlabel='Age band (years)', ylabel='±2 coverage (%)', title='Z2 calibration in older CN (9 strata)')
        ax.legend(frameon=False, ncol=3, loc='lower center')
        save_publication_figure(fig, S('S42_Fig6B-strata_calibration')); plt.show(); plt.close(fig)
    fig_row('4.2', 'Z2 calibration by age band and PC', 'Fig 6B (strata NEW)', 'S42_Fig6B-strata_calibration', [oz_p])
'''

C43 = r'''
# 4.3 M01u comparator (A1 main run, figure6_modeling/outputs/task4_log_a1; per figure6_modeling/README.md).
A1 = F6/'task4_log_a1'
m_p, c_p, dl_p = A1/'model_mll.csv', A1/'calibration.csv', A1/'delta_mll.csv'
if used(m_p, c_p, dl_p):
    mm, cc, dl = pd.read_csv(m_p), pd.read_csv(c_p), pd.read_csv(dl_p)
    display(mm); display(dl)
    cal = cc[cc.band.eq('all') & cc.z_method.eq('predictive')] if 'z_method' in cc else cc
    display(cal)
    rows = [{'quantity': f'{r.model} MLL', 'value': r.mll, 'source': m_p.name} for r in mm.itertuples()]
    rows += [{'quantity': f'{r.model} ±2 coverage (all depths)', 'value': r.coverage_2, 'source': c_p.name} for r in cal.itertuples()]
    rows += [{'quantity': f'ΔMLL {r.contrast}', 'value': r.delta_mll, 'ci_low': r.ci_low, 'ci_high': r.ci_high, 'source': dl_p.name} for r in dl.itertuples()]
    key_numbers('4.3', rows)
'''
SECTION_CODE.update({'4.1': C41, '4.2': C42, '4.3': C43})
