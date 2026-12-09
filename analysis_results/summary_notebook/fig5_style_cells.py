"""Figure 5 style cells for the summary notebook (original plot_figure5.ipynb style, new groupings)."""

STYLE = r'''
# --- Figure 5 style (copied from analysis_results/figure5/notebooks/plot_figure5.ipynb; plotting only) ---
import matplotlib as mpl, textwrap
F5 = {"blue": "#4B74B2", "light_blue": "#90BEE0", "orange": "#FC8C5A", "red": "#DB3124",
      "pale_yellow": "#FFDF92", "gray": "#8A8A8A", "reference": "#333333"}
F5_POINT = dict(fmt="o", markersize=9.0, markerfacecolor="white", markeredgewidth=1.6,
                elinewidth=1.5, capsize=3, capthick=1.2, zorder=3)
F5_RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
         "text.color": "#333333", "axes.labelcolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
         "axes.edgecolor": "#555555", "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": False, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42}
SRC_UNIFIED = ROOT/'analysis_results/spatial_scale_unified/outputs/summary'
SRC_REP = ROOT/'analysis_results/representation_step1/outputs/summary_mixed_depth'
SRC_PAIR = ROOT/'analysis_results/representation_step1/outputs/summary_mixed_depth_paired'
ANALYSES = [("primary", "Primary"), ("thickness_adjusted", "Thickness adjusted")]

def f5_read(p):
    if not p.exists():
        issues.append('Missing: '+str(p.relative_to(ROOT))); display(Markdown('**Pending / not found:** `'+str(p.relative_to(ROOT))+'`')); return None
    source(str(p.relative_to(ROOT/'analysis_results'))); return pd.read_csv(p)

def f5_bracket(ax, x1, x2, y, text, h):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], color="#333333", lw=1.25, clip_on=False, zorder=6)
    ax.text((x1+x2)/2, y+h*1.4, text, ha="center", va="bottom", fontsize=9.5, color="#333333", zorder=7)

def f5_group_panel(ax, rows, labels, colors, title, brackets=(), ylim=None):
    """Vertical grouped panel as in Figure 5B–D: open circles, colored 95% CI, value label above CI."""
    x = np.arange(len(rows))
    for xi, (_, r), c in zip(x, rows.iterrows(), colors):
        ax.errorbar(xi, r.est, yerr=[[r.est-r.lo], [r.hi-r.est]], color=c, ecolor=c, markeredgecolor=c, **F5_POINT)
        ax.annotate(f"{r.est:.3f}", (xi, r.hi), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9.5, fontweight="semibold", bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": .8})
    if ylim: ax.set_ylim(*ylim)
    span = ax.get_ylim()[1]-ax.get_ylim()[0]
    for i, (a, b, text) in enumerate(brackets):
        top = rows.iloc[[a, b]].hi.max() + span*(0.10 + 0.13*i)
        f5_bracket(ax, a, b, top, text, span*0.03)
    ax.set_xticks(x, labels); ax.set_xlim(-.5, len(rows)-.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(axis="x", width=1.0, length=4, pad=6, labelsize=9); ax.tick_params(axis="y", width=1.0, length=4, labelsize=10)

def f5_forest(ax, rows, labels, colors, title, xlabel):
    """Horizontal panel as in Figure 5A, used here for paired differences (reference line at 0)."""
    y = np.arange(len(rows))
    for yi, (_, r), c in zip(y, rows.iterrows(), colors):
        ax.errorbar(r.est, yi, xerr=[[r.est-r.lo], [r.hi-r.est]], color=c, ecolor=c, markeredgecolor=c, **F5_POINT)
        ax.text(1.02, yi, f"{r.est:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9.5, clip_on=False)
    ax.axvline(0, color=F5["gray"], lw=.9, ls="--", zorder=1)
    ax.set_yticks(y, labels, fontsize=10); ax.invert_yaxis()
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel(xlabel, fontsize=11); ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)

def f5_save(fig, stem):
    for ext in ("png", "svg"): fig.savefig(FIG/(stem+"."+ext), dpi=300, bbox_inches="tight", facecolor="white")
    plt.show(); plt.close(fig)

def f5_shared_ylim(frames, pad_top=0.30):
    lo = min(f.lo.min() for f in frames); hi = max(f.hi.max() for f in frames)
    return (np.floor(lo*20)/20, hi + (hi-lo+1e-9)*pad_top)

def fmt_ci(r): return f"{r.est:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
'''

S24 = r'''
# 2.4 redrawn in the original Figure 5 style. Grouping: ico3 → ico4 → ico5 → full fsaverage (log MD, unified config).
# Values are read directly; only the column renaming below is applied. Bracket text = paired ΔR²(scale − ico4) [95% CI].
m = f5_read(SRC_UNIFIED/'representation_metrics.csv'); pr = f5_read(SRC_UNIFIED/'paired_delta_r2_vs_ico4.csv')
if m is not None and pr is not None:
    order = ['ico3', 'ico4', 'ico5', 'fsaverage']
    lab = ['ico3', 'ico4', 'ico5', 'Full\nfsaverage']
    col = [F5['light_blue'], F5['red'], F5['orange'], F5['blue']]
    panels, out = [], []
    for a, _ in ANALYSES:
        r = m[(m.analysis == a) & (m.md_transform == 'log')].set_index('scale').loc[order]
        r = r.rename(columns={'delta_r2': 'est', 'delta_r2_ci_low': 'lo', 'delta_r2_ci_high': 'hi'})[['est', 'lo', 'hi']]
        panels.append(r)
        p = pr[(pr.analysis == a) & (pr.md_transform == 'log') & (pr.test == 'two_sided_difference')].set_index('scale')
        for s in ['ico3', 'ico5', 'fsaverage']:
            q = p.loc[s]; out.append({'analysis': a, 'scale': s, 'reference': 'ico4', 'delta_r2_difference': q.delta_r2_difference,
                                       'ci_low': q.ci_low, 'ci_high': q.ci_high, 'p_holm_32': q.p_holm_32})
    yl = f5_shared_ylim(panels, .45)
    with mpl.rc_context(F5_RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
        for ax, (a, title), r in zip(axes, ANALYSES, panels):
            p = pr[(pr.analysis == a) & (pr.md_transform == 'log') & (pr.test == 'two_sided_difference')].set_index('scale')
            br = [(1, order.index(s), 'Δ ' + fmt_ci(pd.Series({'est': p.loc[s].delta_r2_difference, 'lo': p.loc[s].ci_low, 'hi': p.loc[s].ci_high})))
                  for s in ['ico3', 'fsaverage']]
            f5_group_panel(ax, r, lab, col, title, br, yl)
        axes[0].set_ylabel('ΔR² over covariates', fontsize=11)
        fig.suptitle('Point-sampling density', fontsize=13, fontweight='bold', y=1.02)
        f5_save(fig, 'S24_Fig5_sampling_density_sequence')
    pd.DataFrame(out).to_csv(TAB/'S24_Fig5_sampling_density_sequence.csv', index=False); display(pd.DataFrame(out).round(4))
'''

S25 = r'''
# 2.5 redrawn in the original Figure 5 style. Grouping: regional mean MD vs ico4 column mean MD, primary and thickness adjusted.
# Bracket = paired ΔR²(column mean − regional mean) [95% CI] and Holm p (38-test family) read from the paired output.
m = f5_read(SRC_REP/'mixed_depth_representation_metrics.csv'); pr = f5_read(SRC_PAIR/'paired_delta_r2_comparisons.csv')
REP = {'R-reg-mean': 'Regional\nmean MD', 'R-reg-prof': 'Regional\nMD profile', 'R-col-mean': 'ico4 column\nmean MD',
       'R-col-full': 'ico4 column\nfull profile', 'R-col-pca-3': 'ico4 column\nPCA-3'}
def rep_rows(a, keys):
    r = m[m.analysis == a].set_index('representation').loc[keys]
    return r.rename(columns={'delta_r2': 'est', 'delta_r2_ci_low': 'lo', 'delta_r2_ci_high': 'hi'})[['est', 'lo', 'hi']]
def pair(a, x, ref):
    q = pr[(pr.analysis == a) & (pr.representation == x) & (pr.reference == ref)]
    return q.iloc[0] if len(q) == 1 else None
if m is not None and pr is not None:
    keys = ['R-reg-mean', 'R-col-mean']; panels = [rep_rows(a, keys) for a, _ in ANALYSES]; yl = f5_shared_ylim(panels, .40)
    out = []
    with mpl.rc_context(F5_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.09, 4.2), sharey=True)
        for ax, (a, title), r in zip(axes, ANALYSES, panels):
            q = pair(a, 'R-col-mean', 'R-reg-mean')
            txt = f"Δ {q.delta_r2_difference:+.3f} [{q.ci_low:+.3f}, {q.ci_high:+.3f}]\nHolm p = {q.p_holm_38:.4f}"
            f5_group_panel(ax, r, [REP[k] for k in keys], [F5['blue'], F5['red']], title, [(0, 1, txt)], yl)
            out.append({'analysis': a, 'comparison': 'R-col-mean − R-reg-mean', 'delta_r2_difference': q.delta_r2_difference,
                        'ci_low': q.ci_low, 'ci_high': q.ci_high, 'p_holm_38': q.p_holm_38, 'criterion_passed': q.criterion_passed})
        axes[0].set_ylabel('ΔR² over covariates', fontsize=11)
        fig.suptitle('Column versus region', fontsize=13, fontweight='bold', y=1.02)
        f5_save(fig, 'S25_Fig5_column_versus_region')
    pd.DataFrame(out).to_csv(TAB/'S25_Fig5_column_versus_region.csv', index=False); display(pd.DataFrame(out).round(4))
'''

S32 = r'''
# 3.2 redrawn in the original Figure 5C style. Grouping: column mean → full 21-depth column → PCA-3 column.
# Bracket = PCA-3 vs full column non-inferiority (margin −0.01), read from the paired output.
# A paired (full column − column mean) difference is NOT present in the paired outputs, so it is not drawn and is listed under Open checks.
if m is not None and pr is not None:
    keys = ['R-col-mean', 'R-col-full', 'R-col-pca-3']; panels = [rep_rows(a, keys) for a, _ in ANALYSES]; yl = f5_shared_ylim(panels, .40)
    out = []
    with mpl.rc_context(F5_RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
        for ax, (a, title), r in zip(axes, ANALYSES, panels):
            q = pair(a, 'R-col-pca-3', 'R-col-full')
            txt = f"Δ {q.delta_r2_difference:+.4f} [{q.ci_low:+.4f}, {q.ci_high:+.4f}]\nnon-inferior, Holm p = {q.p_holm_38:.4f}"
            f5_group_panel(ax, r, [REP[k] for k in keys], [F5['blue'], F5['red'], F5['orange']], title, [(1, 2, txt)], yl)
            out.append({'analysis': a, 'comparison': 'R-col-pca-3 − R-col-full (non-inferiority, margin −0.01)', 'delta_r2_difference': q.delta_r2_difference,
                        'ci_low': q.ci_low, 'ci_high': q.ci_high, 'p_holm_38': q.p_holm_38, 'criterion_passed': q.criterion_passed})
            for k in keys: out.append({'analysis': a, 'comparison': k + ' marginal ΔR²', 'delta_r2_difference': r.loc[k].est, 'ci_low': r.loc[k].lo, 'ci_high': r.loc[k].hi})
        axes[0].set_ylabel('ΔR² over covariates', fontsize=11)
        fig.suptitle('Adding depth at the column level', fontsize=13, fontweight='bold', y=1.02)
        f5_save(fig, 'S32_Fig5C_added_depth_at_column_level')
    issues.append('3.2: paired ΔR²(R-col-full − R-col-mean) not found in representation_step1 paired outputs; expected +0.016 [−0.022, 0.048] / adjusted +0.026 [−0.004, 0.052] cannot be verified (marginal difference 0.519−0.506 = 0.014 is not a paired estimate).')
    pd.DataFrame(out).to_csv(TAB/'S32_Fig5C_added_depth_at_column_level.csv', index=False); display(pd.DataFrame(out).round(4))
'''

S33 = r'''
# 3.3 Spatial versus depth increments, primary vs thickness adjusted, drawn in the Figure 5A horizontal style.
# All values are paired ΔR² differences read from the paired output (no arithmetic on marginals).
if pr is not None:
    comps = [('R-col-mean', 'R-reg-mean', 'Spatial: column mean − regional mean'),
             ('R-reg-prof', 'R-reg-mean', 'Depth (region): regional profile − regional mean'),
             ('R-col-full', 'R-reg-prof', 'Spatial (with depth): column full − regional profile'),
             ('R-col-full', 'R-reg-mean', 'Spatial + depth: column full − regional mean')]
    rows, labels, colors, out = [], [], [], []
    for x, ref, name in comps:
        for (a, title), c in zip(ANALYSES, [F5['blue'], F5['orange']]):
            q = pair(a, x, ref)
            if q is None: issues.append(f'3.3: missing paired {x} − {ref} ({a})'); continue
            rows.append({'est': q.delta_r2_difference, 'lo': q.ci_low, 'hi': q.ci_high}); labels.append(f"{name}\n({title.lower()})"); colors.append(c)
            out.append({'analysis': a, 'comparison': f'{x} − {ref}', 'delta_r2_difference': q.delta_r2_difference, 'ci_low': q.ci_low, 'ci_high': q.ci_high})
    with mpl.rc_context(F5_RC):
        fig, ax = plt.subplots(figsize=(7.09, 0.55*len(rows)+1.4))
        f5_forest(ax, pd.DataFrame(rows), labels, colors, 'Spatial and depth increments', 'Paired ΔR² difference')
        f5_save(fig, 'S33_NEW_spatial_and_depth_increments')
    pd.DataFrame(out).to_csv(TAB/'S33_NEW_spatial_and_depth_increments.csv', index=False); display(pd.DataFrame(out).round(4))
'''

S25_LOAD = r'''
# Load representation metrics and paired comparisons (same files as section 2.5).
m = f5_read(SRC_REP/'mixed_depth_representation_metrics.csv'); pr = f5_read(SRC_PAIR/'paired_delta_r2_comparisons.csv')
def pair(a, x, ref):
    q = pr[(pr.analysis == a) & (pr.representation == x) & (pr.reference == ref)]
    return q.iloc[0] if len(q) == 1 else None
'''
