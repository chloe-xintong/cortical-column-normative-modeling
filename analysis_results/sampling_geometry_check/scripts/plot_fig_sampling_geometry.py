"""Four-panel FigS_sampling_geometry: (a) pial endpoint error by curvature, gyral and sulcal
separately; (b) ribbon containment by depth; (c) blurred GM purity by depth; (d) noise correlation
by geodesic distance. Reads only the committed summary tables."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
COL = {'O3': '#15803d', 'O2-FS': '#ea580c'}
SUF = ['0-20', '20-40', '40-60', '60-80', '80-90', '90-99', '99-100']

e = pd.read_csv(OUT / 'endpoint_error.csv')
r = pd.read_csv(OUT / 'ribbon_containment.csv')
p = pd.read_csv(OUT / 'blurred_purity.csv')
n = pd.read_csv(OUT / 'noise_smoothness.csv')
nn = pd.read_csv(OUT / 'noise_nearest_neighbor_by_subject.csv')

fig, ax = plt.subplots(2, 2, figsize=(10, 8))
a = ax[0, 0]
x = np.arange(len(SUF))
for m in ('O2-FS', 'O3'):
    for side, ls, mk in (('sulcal_pos', '-', 'o'), ('gyral_neg', '--', 's')):
        s = e[(e.method == m) & (e.endpoint == 'pial')].set_index('curvature_bin').loc[[f'{side}_{k}' for k in SUF]]
        lab = f"{m}, {'sulcal (curv > 0)' if side == 'sulcal_pos' else 'gyral (curv < 0)'}"
        a.plot(x, s.median_mm, ls, marker=mk, color=COL[m], label=lab + ' median', ms=4)
        a.fill_between(x, s.median_mm, s.p95_mm, color=COL[m], alpha=.08 if side == 'sulcal_pos' else .04)
        a.plot(x, s.p95_mm, ls, color=COL[m], lw=.7, alpha=.6)
a.set_xticks(x, [f'{k}%' for k in SUF], fontsize=7)
a.set_xlabel('|curvature| percentile bin within sign')
a.set_ylabel('pial-end distance to pial surface (mm)')
a.set_title('a  Endpoint error (lines: median; thin: 95th pct)', loc='left', fontsize=9)
a.legend(fontsize=6.5, frameon=False)

b = ax[0, 1]
for m in ('O2-FS', 'O3'):
    s = r[(r.method == m) & (r.curvature_bin == 'all')].sort_values('depth')
    b.plot(s.depth, s.fraction_gm_same_hemi, '-o', ms=3, color=COL[m], label=f'{m}: cortical GM')
    b.plot(s.depth, s.fraction_wm, ':', color=COL[m], label=f'{m}: WM')
    b.plot(s.depth, s.fraction_outside_gm, '--', color=COL[m], lw=.9, label=f'{m}: outside GM')
b.set_xlabel('depth fraction (0 = pial, 1 = white)')
b.set_ylabel('fraction of sampling points')
b.set_title('b  Ribbon containment (ribbon.mgz labels)*', loc='left', fontsize=9)
b.legend(fontsize=6.5, frameon=False, ncol=2)

c = ax[1, 0]
for m in ('O2-FS', 'O3'):
    s = p[(p.method == m) & (p.curvature_bin == 'all') & (p.fwhm_mm == 2.12) & ~p.depth.str.contains('_')].copy()
    s['d'] = s.depth.astype(float)
    s = s.sort_values('d')
    c.plot(s.d, s.gm_purity_median, '-o', ms=3, color=COL[m], label=f'{m} median')
    c.fill_between(s.d, s.gm_purity_p05, s.gm_purity_p95, color=COL[m], alpha=.12, label=f'{m} 5–95th pct')
for lo, hi in ((.20, .35), (.65, .80)):
    c.axvspan(lo, hi, color='k', alpha=.05)
c.set_xlabel('depth fraction (0 = pial, 1 = white)')
c.set_ylabel('blurred GM purity (FWHM 2.12 mm)')
c.set_title('c  Blurred GM purity (shaded: outer 20–35%, inner 65–80%)', loc='left', fontsize=9)
c.legend(fontsize=6.5, frameon=False)

d = ax[1, 1]
for m in ('O2-FS', 'O3'):
    s = n[n.method == m].dropna(subset=['r_mean'])
    mid = (s.bin_lo_mm + s.bin_hi_mm) / 2
    d.errorbar(mid, s.r_mean, yerr=s.r_sd, fmt='-o', ms=3, capsize=2, color=COL[m], label=f'{m} (mean ± SD, 20 subjects)')
d.axhline(0, color='k', lw=.6)
d.axvline(nn.nn_distance_median_mm.median(), color='grey', ls=':', lw=1)
d.text(nn.nn_distance_median_mm.median() + .3, .045, 'ico4 nearest\nneighbour', fontsize=6.5, color='grey')
d.set_ylim(-.06, .06)
d.set_xlabel('geodesic distance on fsaverage white (mm)')
d.set_ylabel('white-noise correlation between ico4 nodes')
d.set_title('d  Noise correlation at depth 0.5', loc='left', fontsize=9)
d.legend(fontsize=6.5, frameon=False)

fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'FigS_sampling_geometry.{ext}', dpi=300)

caption = (
    "FigS_sampling_geometry. O3 versus O2-FS sampling geometry in 20 CN subjects, each method at its own native "
    "sampling points (O2-FS: all subject cortex vertices; O3: all valid fsaverage columns). "
    "(a) Exact distance from the depth-0 sample to the subject pial surface by subject-curvature bin, sulcal "
    "(curv > 0) and gyral (curv < 0) separately; O3 endpoints lie on the pial surface (all 0). "
    "(b) Fraction of samples in same-hemisphere cortical GM, WM and outside GM on FreeSurfer ribbon.mgz, by depth. "
    "*Ribbon containment near the boundaries is affected by the 1 mm voxel discretisation of the labels and is "
    "not used as an accuracy measure. "
    "(c) GM purity of a Gaussian-blurred (FWHM 2.12 mm) ribbon GM indicator, median and 5th–95th percentile; "
    "grey bands mark the outer 20–35% and inner 65–80% contrast bands. "
    "(d) Within-subject correlation of white noise sampled at depth 0.5 between ico4 node pairs, by 2 mm geodesic bin; "
    "O2-FS uses the complete mri_vol2surf --trgsubject fsaverage workflow. Dotted line: median ico4 nearest-neighbour distance."
)
(OUT / 'FigS_sampling_geometry.caption.txt').write_text(caption + '\n')
print('saved')
