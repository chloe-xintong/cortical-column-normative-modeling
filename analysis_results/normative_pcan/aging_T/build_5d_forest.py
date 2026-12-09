"""Build the requested 68-row A8 DK supplement and 34-row forest figure."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'analysis_results/summary_notebook'))
import paper1_plot_style as style  # noqa: E402

LOBE_ORDER = ['Frontal', 'Parietal', 'Temporal', 'Occipital', 'Cingulate', 'Insula']
LOBE = {
    'Frontal': 'caudalmiddlefrontal frontalpole lateralorbitofrontal medialorbitofrontal paracentral parsopercularis parsorbitalis parstriangularis precentral rostralmiddlefrontal superiorfrontal',
    'Parietal': 'inferiorparietal postcentral precuneus superiorparietal supramarginal',
    'Temporal': 'bankssts entorhinal fusiform inferiortemporal middletemporal parahippocampal superiortemporal temporalpole transversetemporal',
    'Occipital': 'cuneus lateraloccipital lingual pericalcarine',
    'Cingulate': 'caudalanteriorcingulate isthmuscingulate posteriorcingulate rostralanteriorcingulate',
    'Insula': 'insula',
}
REGION_LOBE = {r: lobe for lobe, names in LOBE.items() for r in names.split()}
ABBR = {
    'bankssts': 'banksSTS', 'caudalanteriorcingulate': 'cACC', 'caudalmiddlefrontal': 'cMFG',
    'cuneus': 'Cun', 'entorhinal': 'Ent', 'frontalpole': 'FP', 'fusiform': 'Fus',
    'inferiorparietal': 'IPL', 'inferiortemporal': 'ITG', 'insula': 'Ins',
    'isthmuscingulate': 'IstC', 'lateraloccipital': 'LOC', 'lateralorbitofrontal': 'lOFC',
    'lingual': 'Ling', 'medialorbitofrontal': 'mOFC', 'middletemporal': 'MTG',
    'paracentral': 'ParaC', 'parahippocampal': 'PHG', 'parsopercularis': 'pOper',
    'parsorbitalis': 'pOrb', 'parstriangularis': 'pTri', 'pericalcarine': 'PeriCal',
    'postcentral': 'PostC', 'posteriorcingulate': 'PCC', 'precentral': 'PreC',
    'precuneus': 'Prec', 'rostralanteriorcingulate': 'rACC', 'rostralmiddlefrontal': 'rMFG',
    'superiorfrontal': 'SFG', 'superiorparietal': 'SPL', 'superiortemporal': 'STG',
    'supramarginal': 'SMG', 'temporalpole': 'TP', 'transversetemporal': 'TTG',
}
COLORS = {1: '#0072B2', 2: '#E69F00', 3: '#009E73'}


def make_table():
    a8 = pd.read_csv(HERE / 'a8_dk68_inference.csv')
    assert len(a8) == 204 and set(a8.region.str.split('_').str[1]) == set(REGION_LOBE) == set(ABBR)
    v2 = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/v2_simulation/r9_dk_regions.csv')
    v2 = v2.loc[(v2.condition == 'A_primary_ventricle_median_primary_md') & (v2.outcome == 'R9_A_original')].copy()
    assert len(v2) == 34 and set(v2.region) == set(REGION_LOBE)
    v2['pv_fraction_R9A'] = np.where(v2.beta_obs.ne(0), v2.beta_sim / v2.beta_obs, np.nan)
    fractions = v2.set_index('region').pv_fraction_R9A
    wide = a8.pivot(index='region', columns='pc', values=['delta_T_equivalent', 'ci95_low', 'ci95_high', 'q_BH_204', 'significant_q05'])
    rows = []
    for full, row in wide.iterrows():
        hemi, region = full.split('_', 1)
        d = {'region': region, 'hemisphere': hemi, 'lobe': REGION_LOBE[region]}
        for pc in (1, 2, 3):
            p = f'PC{pc}_'
            for field, source in [('delta', 'delta_T_equivalent'), ('ci_low', 'ci95_low'),
                                  ('ci_high', 'ci95_high'), ('q', 'q_BH_204'), ('significant', 'significant_q05')]:
                d[p + field] = row[(source, pc)]
        d['pv_fraction_R9A'] = fractions.get(region, np.nan)
        rows.append(d)
    table = pd.DataFrame(rows)
    means = table.groupby('region').PC1_delta.mean()
    region_order = sorted(REGION_LOBE, key=lambda r: (LOBE_ORDER.index(REGION_LOBE[r]), -means[r], r))
    rank = {r: i for i, r in enumerate(region_order)}
    table['_rank'] = table.region.map(rank)
    table['_hemi'] = table.hemisphere.map({'lh': 0, 'rh': 1})
    table = table.sort_values(['_rank', '_hemi']).drop(columns=['_rank', '_hemi']).reset_index(drop=True)
    assert len(table) == 68 and table.region.nunique() == 34
    table.to_csv(HERE / 'TableS_A8_DK68.csv', index=False, na_rep='')
    table.to_excel(HERE / 'TableS_A8_DK68.xlsx', index=False)
    return table, region_order


def make_figure(table, region_order):
    style.configure()
    fig, axs = plt.subplots(1, 4, figsize=(183 / 25.4, 200 / 25.4), sharey=True,
                            gridspec_kw={'width_ratios': [1, 1, 1, .65], 'wspace': .10})
    y = {}
    group_pos = {}
    pos = 0.0
    for lobe in LOBE_ORDER:
        regs = [r for r in region_order if REGION_LOBE[r] == lobe]
        group_pos[lobe] = (pos, pos + len(regs) - 1)
        for r in regs:
            y[r] = pos
            pos += 1
        pos += .55
    all_low = min(table[f'PC{pc}_ci_low'].min() for pc in (1, 2, 3))
    all_high = max(table[f'PC{pc}_ci_high'].max() for pc in (1, 2, 3))
    left = min(-.05, all_low - .04)
    right = all_high + .05
    for pc, ax in zip((1, 2, 3), axs[:3]):
        ax.axvline(0, color='.55', lw=.5, ls='--', zorder=0)
        for row in table.itertuples(index=False):
            yy = y[row.region] + (-.15 if row.hemisphere == 'lh' else .15)
            delta, lo, hi, sig = [getattr(row, f'PC{pc}_{name}') for name in ('delta', 'ci_low', 'ci_high', 'significant')]
            ax.plot([lo, hi], [yy, yy], color=COLORS[pc], lw=.65, zorder=2)
            ax.plot(delta, yy, marker='o' if row.hemisphere == 'lh' else '^', ms=3.2,
                    color=COLORS[pc] if sig else 'white', mec=COLORS[pc], mew=.65, ls='none', zorder=3)
        ax.set_xlim(left, right)
        meaning = {1: 'Overall level', 2: 'Outer − inner', 3: 'Boundaries − middle'}[pc]
        ax.set_title(f'PC{pc}  {meaning}', color=COLORS[pc], fontweight='bold', fontsize=6.5)
        ax.set_xlabel('Δ55→75 (T equivalent)')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    ax = axs[3]
    ax.axvline(.5, color='.55', lw=.5, ls='--', zorder=0)
    for region in region_order:
        fraction = table.loc[table.region.eq(region), 'pv_fraction_R9A'].iloc[0]
        if np.isfinite(fraction):
            if fraction >= 0:
                ax.barh(y[region], min(fraction, 1), height=.38, color='.45', edgecolor='none', zorder=2)
                if fraction > 1:
                    ax.plot(.985, y[region], marker='>', ms=2.3, color='.2', clip_on=False)
            else:
                ax.plot(0, y[region], marker='o', ms=3.1, mfc='white', mec='.35', mew=.75,
                        ls='none', zorder=3, clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_title('Partial volume', fontweight='bold')
    ax.set_xlabel(r'$\beta_{\mathrm{sim}}/\beta_{\mathrm{obs}}$' + '\nDepth contrast (model A)', fontsize=5.5)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    axs[0].set_yticks([y[r] for r in region_order], [ABBR[r] for r in region_order], fontsize=6)
    axs[0].tick_params(axis='y', pad=2)
    for other in axs[1:]:
        other.tick_params(labelleft=False)
    axs[0].invert_yaxis()
    axs[0].set_ylim(pos - .65, -.65)
    for lobe, (first, last) in group_pos.items():
        axs[0].text(-.76, (first + last) / 2, lobe, transform=axs[0].get_yaxis_transform(),
                    ha='left', va='center', fontsize=6, rotation=90)
    handles = [Line2D([], [], marker='o', ls='none', ms=4, mfc='.25', mec='.25', label='Left hemisphere'),
               Line2D([], [], marker='^', ls='none', ms=4, mfc='.25', mec='.25', label='Right hemisphere'),
               Line2D([], [], marker='o', ls='none', ms=4, mfc='.25', mec='.25', label='Filled: q < 0.05')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.61, .996), ncol=3,
               frameon=False, handletextpad=.3, columnspacing=1, fontsize=6)
    fig.subplots_adjust(left=.25, right=.99, bottom=.085, top=.94)
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(HERE / 'FigS_A8_DK_forest.pdf')
        fig.savefig(HERE / 'FigS_A8_DK_forest.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    t, order = make_table()
    make_figure(t, order)
    print('Wrote 68-row table and forest figure')
