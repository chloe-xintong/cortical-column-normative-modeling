"""Paper-style A10 baseline depth-contrast summary (read-only outputs)."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / 'analysis_results/summary_notebook'))
import paper1_plot_style as style  # noqa: E402

# granularity order (top to bottom)
ORDER = {'economo': ['agranular', 'frontal', 'parietal', 'polar', 'granular'],
         'mesulam': ['idiotypic', 'unimodal', 'heteromodal', 'paralimbic']}


def main():
    r = pd.read_csv(HERE / 'baseline_results.csv')
    node = pd.read_csv(HERE / 'atlas_nodes.csv').merge(pd.read_csv(HERE / 'baseline_node_maps.csv'), on=['node_position','region','hemisphere','fsaverage_vertex_id'])
    dk = pd.read_csv(HERE / 'atlas_dk68.csv').merge(pd.read_csv(HERE / 'baseline_dk_maps.csv'), on='region')
    style.configure()
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 82 / 25.4), gridspec_kw={'width_ratios':[1,1,1.25]})
    for ax, atlas, color in [(axes[0], 'economo', '#0072B2'), (axes[1], 'mesulam', '#E69F00')]:
        part = r[(r.outcome=='depth_contrast')&(r.atlas==atlas)&(r.test=='class_mean')]
        names = ORDER[atlas]
        assert set(names) == set(part.class_name)
        om = r[(r.outcome=='depth_contrast')&(r.atlas==atlas)&(r.test=='omnibus')].set_index('level').spin_p
        for lvl, marker, shift in [('node','o',-.11),('dk','^',.11)]:
            d=part[part.level==lvl].set_index('class_name').loc[names]
            x=d.estimate.to_numpy()
            lo=d.ci95_low.to_numpy();hi=d.ci95_high.to_numpy()
            y=np.arange(len(names))+shift
            ax.errorbar(x,y,xerr=np.vstack([x-lo,hi-x]),fmt=marker,ms=3.5,
                        mfc=color if lvl=='node' else 'white',mec=color,color=color,
                        ecolor=color,elinewidth=.7,capsize=1.5,ls='none',label='Nodes' if lvl=='node' else 'DK regions')
        ax.set_yticks(range(len(names)),names)
        ax.invert_yaxis();ax.axvline(0,color='.6',lw=.5,ls='--')
        ax.set_title(('von Economo types' if atlas=='economo' else 'Mesulam levels')
                     + f"\nomnibus spin p: nodes {om['node']:.3f}, DK {om['dk']:.3f}", fontsize=7)
        ax.set_xlabel('Outer − inner MD\n(10⁻³ mm²/s)')
        ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2], frameon=False, fontsize=6,
               loc='lower center', bbox_to_anchor=(.33, .0), ncol=2)
    ax=axes[2]
    ax.scatter(node.layer_iv_fraction,node.depth_contrast,s=1.5,color='#009E73',alpha=.12,rasterized=True)
    ax.scatter(dk.layer_iv_fraction_mean,dk.depth_contrast,s=12,facecolor='white',edgecolor='#006F52',lw=.6,zorder=3)
    for level, x, y, at in [('node',node.layer_iv_fraction,node.depth_contrast,.96),
                             ('dk',dk.layer_iv_fraction_mean,dk.depth_contrast,.88)]:
        row=r[(r.level==level)&(r.outcome=='depth_contrast')&(r.atlas=='layer_iv')&(r.test=='iv_spearman')].iloc[0]
        ax.text(.02,at,f"{level}: ρ = {row.estimate:.2f}, spin p = {row.spin_p:.3f}",transform=ax.transAxes,fontsize=6,va='top')
    loo = pd.read_csv(HERE / 'amendment1_dk_loo.csv').iloc[1:]
    ax.text(.02,.80,f"dk leave-one-out (post hoc): ρ {loo.rho.min():.2f}–{loo.rho.max():.2f},\nspin p {loo.spin_p.min():.3f}–{loo.spin_p.max():.3f}",
            transform=ax.transAxes,fontsize=5.5,va='top',color='.35')
    ax.set(xlabel='BigBrain layer-IV share',ylabel='Outer − inner MD\n(10⁻³ mm²/s)',title='Continuous granularity')
    fig.subplots_adjust(left=.08,right=.99,bottom=.25,top=.91,wspace=.48)
    with plt.rc_context({'savefig.bbox':None}):
        fig.savefig(HERE / 'FigS_A10_baseline.pdf')
        fig.savefig(HERE / 'FigS_A10_baseline.png',dpi=300)
    plt.close(fig)


if __name__=='__main__':
    main()
