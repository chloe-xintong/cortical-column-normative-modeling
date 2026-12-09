"""Fig 3d (main) and its k = 50 mirror (supplement): forest plot of the S3-8 family R1-I2.

Points + 95% CI of the ΔR² difference, 0 line, two groups (Node, Region), short labels, '*' = Holm p < 0.05 (main only;
the k = 50 version has no Holm test). Column blue for all points. Numbers go to the caption and TableS_baseline_contrasts.csv.
Input: baseline_contrasts.csv (summarize_baseline.py).
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE = '#0072B2'
MM = 1 / 25.4
ROWS = [('Node', [('N1', 'vs vol2surf'), ('N2', 'vs thickness'), ('I2', 'thickness + profile')]),
        ('Region', [('R1', 'vs DK MD'), ('R2', 'vs DK thickness'), ('I1', 'thickness + profile')])]


def draw(con, version, out):
    est, lo, hi = (('diff', 'ci95_low', 'ci95_high') if version == 'main'
                   else ('k50_diff', 'k50_ci95_low', 'k50_ci95_high'))
    plt.rcParams.update({'font.size': 7, 'font.family': 'sans-serif', 'axes.linewidth': .6})
    fig, ax = plt.subplots(figsize=(70 * MM, 55 * MM))
    y, ticks, labels, groups = 0, [], [], []
    for gname, items in ROWS:
        groups.append((gname, y))
        y += 1
        for cid, lab in items:
            r = con.loc[cid]
            ax.plot([r[lo], r[hi]], [y, y], color=BLUE, lw=1, solid_capstyle='butt')
            ax.plot(r[est], y, 'o', color=BLUE, ms=4)
            if version == 'main' and r.p_holm < .05:
                ax.text(r[hi], y, ' *', color='black', va='center', ha='left', fontsize=8)
            ticks.append(y); labels.append(lab)
            y += 1
    ax.axvline(0, color='#999999', ls='--', lw=.6, zorder=0)
    ax.set_yticks(ticks, labels)
    for gname, gy in groups:
        ax.text(0, gy, gname, transform=ax.get_yaxis_transform(), ha='right', va='center', fontweight='bold',
                fontsize=7)
        ax.get_yaxis_transform()
    ax.set_ylim(y - .4, -.6)
    ax.tick_params(axis='y', length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel('ΔR² difference (age)' + (', 50 components' if version == 'k50' else ''))
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'{out}.{ext}', dpi=300)
    plt.close(fig)


def main():
    con = pd.read_csv(HERE / 'baseline_contrasts.csv').set_index('id')
    draw(con, 'main', 'Fig3d_baseline_forest')
    draw(con, 'k50', 'FigS_baseline_forest_k50')
    t = con[con.set.eq('family')].reset_index()
    t = t[['id', 'layer', 'a_label', 'b_label', 'diff', 'ci95_low', 'ci95_high', 'p_raw', 'p_holm',
           'k50_diff', 'k50_ci95_low', 'k50_ci95_high', 'k20_diff', 'judgement']]
    t.round(4).to_csv(HERE / 'TableS_baseline_contrasts.csv', index=False)
    print(t.round(3).to_string())


if __name__ == '__main__':
    main()
