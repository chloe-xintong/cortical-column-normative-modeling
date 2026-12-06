"""5D supplement: DK-level scatter of A8 PC1-3 delta and R9 model A slope against the S-A axis and thickness age slope.
Run after run_sa_axis.py. Record: SA_AXIS_COMPARISON_2026-12-06.md.
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'analysis_results/summary_notebook'))
import paper1_plot_style as style  # noqa: E402
from build_5d_forest import COLORS  # noqa: E402

D = HERE / 'sa_axis'
OUTCOMES = [('A8_PC1', 'PC1 Δ 55→75 y', COLORS[1]), ('R9_A', 'Depth contrast slope (R9 A)', '0.25'),
            ('A8_PC2', 'PC2 Δ (reference)', COLORS[2]), ('A8_PC3', 'PC3 Δ (reference)', COLORS[3])]
REFS = [('SA_axis', 'S–A axis rank (Sydnor 2021)'), ('thickness_delta_55_75', 'Thickness Δ 55→75 y (mm)')]


def main():
    dk = pd.read_csv(D / 'dk_maps.csv', index_col=0)
    res = pd.read_csv(D / 'correlations.csv').set_index(['level', 'reference', 'outcome'])
    lh = dk.index.str.startswith('lh_')
    style.configure()
    fig, axs = plt.subplots(2, 4, figsize=(183 / 25.4, 95 / 25.4))
    for r, (ref, rlab) in enumerate(REFS):
        for k, (out, olab, col) in enumerate(OUTCOMES):
            ax = axs[r, k]
            ref_pv = k >= 2
            for m, mk in ((lh, 'o'), (~lh, '^')):
                ax.plot(dk.loc[m, ref], dk.loc[m, out], mk, ms=2.6, mew=.5, mec=col,
                        mfc='none' if ref_pv else col, alpha=.85, ls='none')
            lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + .38 * (hi - lo))
            txt = []
            for lvl, name in (('dk', 'DK'), ('node', 'node')):
                z = res.loc[(lvl, ref, out)]
                txt.append(f'{name}: ρ = {z.rho:.2f}, p$_{{spin}}$ = {z.spin_p:.2f}')
            ax.text(.03, .97, '\n'.join(txt), transform=ax.transAxes, va='top', fontsize=5)
            if r == 0:
                ax.set_title(olab, color=col, fontweight='bold', fontsize=6.5)
            if r == 1:
                ax.set_xlabel(rlab if k == 0 else 'Thickness Δ 55→75 y', fontsize=6)
            if r == 0 and k == 0:
                ax.set_xlabel(rlab, fontsize=6)
            elif r == 0:
                ax.set_xlabel('S–A axis rank', fontsize=6)
            if k == 0:
                ax.set_ylabel('Δ (T-equivalent)', fontsize=6)
            elif k == 1:
                ax.set_ylabel('10⁻³ mm²/s per decade', fontsize=6)
    fig.text(.75, .005, 'PC2, PC3: reference only — largely reproduced by partial volume (Fig. 5F)',
             ha='center', fontsize=5.5, style='italic')
    fig.subplots_adjust(left=.07, right=.99, bottom=.12, top=.93, hspace=.55, wspace=.38)
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'FigS_5D_SA_axis.{ext}', dpi=300)


if __name__ == '__main__':
    main()
