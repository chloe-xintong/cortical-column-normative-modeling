"""A10 exploratory aging figure, using completed Step-3 estimates."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / 'analysis_results/summary_notebook'))
import paper1_plot_style as style

ORDER = {'economo': ['agranular', 'frontal', 'parietal', 'polar', 'granular'],
         'mesulam': ['idiotypic', 'unimodal', 'heteromodal', 'paralimbic']}


def main():
    r = pd.read_csv(HERE / 'aging_results.csv')
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    maps = pd.read_csv(HERE / 'aging_node_maps.csv')
    style.configure()
    fig, axes = plt.subplots(3, 3, figsize=(183 / 25.4, 170 / 25.4))
    outcomes = [('pc1_delta', 'PC1 Δ55→75 (T equivalent)'),
                ('r9_a_slope', 'Depth contrast, model A'),
                ('r9_b_slope', 'Depth contrast, model B')]
    for row, (outcome, ylabel) in enumerate(outcomes):
        for col, aname in enumerate(('economo', 'mesulam')):
            ax = axes[row, col]
            names = ORDER[aname]
            part = r[(r.outcome == outcome) & (r.atlas == aname) & (r.test == 'class_mean')]
            for level, mark, shift in [('node', 'o', -.1), ('dk', '^', .1)]:
                d = part[part.level.eq(level)].set_index('class_name').loc[names]
                val, low, high = (d[k].to_numpy(float) for k in ('estimate', 'ci95_low', 'ci95_high'))
                ax.errorbar(val, np.arange(len(names)) + shift, xerr=np.stack([val-low, high-val]),
                            fmt=mark, ms=3, capsize=1.5, elinewidth=.7, ls='none',
                            color='#0072B2' if aname == 'economo' else '#E69F00',
                            mfc='white' if level == 'dk' else None, label=level)
            ax.set_yticks(range(len(names)), names)
            ax.invert_yaxis(); ax.axvline(0, lw=.5, ls='--', color='.6')
            ax.set_xlabel(ylabel if row == 2 else '')
            if row == 0:
                ax.set_title('von Economo types' if col == 0 else 'Mesulam levels')
            ax.spines[['top','right']].set_visible(False)
        ax = axes[row, 2]
        ax.scatter(atlas.layer_iv_fraction, maps[outcome], s=1.5, alpha=.18,
                   color='#009E73', rasterized=True)
        for level, y in [('node', .95), ('dk', .84)]:
            z = r[(r.outcome == outcome) & (r.atlas == 'layer_iv') &
                  (r.test == 'iv_spearman') & (r.level == level)].iloc[0]
            ax.text(.03, y, f'{level}: ρ={z.estimate:.2f}, spin p={z.spin_p:.3f}, q={z.q_BH_64:.3f}',
                    transform=ax.transAxes, fontsize=5.5, va='top')
        ax.set_xlabel('BigBrain IV share' if row == 2 else '')
        ax.set_ylabel(ylabel)
        if row == 0: ax.set_title('Continuous granularity')
        ax.spines[['top','right']].set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, ['ico4 nodes', 'DK regions'], loc='lower center', ncol=2,
               frameon=False, bbox_to_anchor=(.35, .0))
    fig.subplots_adjust(left=.08, right=.98, bottom=.10, top=.95, wspace=.58, hspace=.60)
    fig.savefig(HERE / 'FigS_A10_aging.pdf')
    fig.savefig(HERE / 'FigS_A10_aging.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
