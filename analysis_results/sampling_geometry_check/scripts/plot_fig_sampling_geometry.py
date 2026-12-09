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
COL = {'O3': '#0072B2', 'O2-FS': '#D55E00'}   # column method = blue; normal projection (vol2surf) = vermillion
SUF = ['0-20', '20-40', '40-60', '60-80', '80-90', '90-99', '99-100']

e = pd.read_csv(OUT / 'endpoint_error.csv')
r = pd.read_csv(OUT / 'ribbon_containment.csv')
p = pd.read_csv(OUT / 'blurred_purity.csv')
n = pd.read_csv(OUT / 'noise_smoothness.csv')
nn = pd.read_csv(OUT / 'noise_nearest_neighbor_by_subject.csv')

fig, ax = plt.subplots(2, 2, figsize=(10, 8))
a = ax[0, 0]
x = np.arange(len(SUF))
m = 'O2-FS'   # O3 endpoints lie on the pial surface by construction (all 0): not drawn
for side, ls, mk in (('sulcal_pos', '-', 'o'), ('gyral_neg', '--', 's')):
    s = e[(e.method == m) & (e.endpoint == 'pial')].set_index('curvature_bin').loc[[f'{side}_{k}' for k in SUF]]
    lab = f"{m}, {'sulcal' if side == 'sulcal_pos' else 'gyral'}"
    a.plot(x, s.median_mm, ls, marker=mk, color=COL[m], label=lab, ms=4)
    a.fill_between(x, s.median_mm, s.p95_mm, color=COL[m], alpha=.08 if side == 'sulcal_pos' else .04)
    a.plot(x, s.p95_mm, ls, color=COL[m], lw=.7, alpha=.6)
a.set_ylim(bottom=0)
a.text(.98, .02, 'O3: 0 by construction', transform=a.transAxes, ha='right', va='bottom', fontsize=7, color=COL['O3'])
a.set_xticks(x, [f'{k}%' for k in SUF], fontsize=7)
a.set_xlabel('|Curvature| percentile')
a.set_ylabel('Pial-end distance (mm)')
a.set_title('a  Endpoint error', loc='left', fontsize=9)
a.legend(fontsize=6.5, frameon=False)

b = ax[0, 1]
for m in ('O2-FS', 'O3'):
    s = r[(r.method == m) & (r.curvature_bin == 'all')].sort_values('depth')
    b.plot(s.depth, s.fraction_gm_same_hemi, '-o', ms=3, color=COL[m], label=f'{m}: cortical GM')
    b.plot(s.depth, s.fraction_wm, ':', color=COL[m], label=f'{m}: WM')
    b.plot(s.depth, s.fraction_outside_gm, '--', color=COL[m], lw=.9, label=f'{m}: outside GM')
b.set_xlabel('Depth (0 = pial, 1 = white)')
b.set_ylabel('Fraction of samples')
b.set_title('b  Ribbon containment', loc='left', fontsize=9)
b.legend(fontsize=6.5, frameon=False, ncol=2)

c = ax[1, 0]
for m in ('O2-FS', 'O3'):
    s = p[(p.method == m) & (p.curvature_bin == 'all') & (p.fwhm_mm == 2.12) & ~p.depth.str.contains('_')].copy()
    s['d'] = s.depth.astype(float)
    s = s.sort_values('d')
    c.plot(s.d, s.gm_purity_median, '-o', ms=3, color=COL[m], label=m)
    for q in ('gm_purity_p05', 'gm_purity_p95'):   # percentile bounds: thin dashed, no fill
        c.plot(s.d, s[q], '--', lw=.6, color=COL[m])
for lo, hi in ((.20, .35), (.65, .80)):
    c.axvspan(lo, hi, color='k', alpha=.05)
c.set_xlabel('Depth (0 = pial, 1 = white)')
c.set_ylabel('GM purity')
c.set_title('c  GM purity after blur', loc='left', fontsize=9)
c.legend(fontsize=6.5, frameon=False)

d = ax[1, 1]
for m, off in (('O2-FS', -.3), ('O3', .3)):   # methods offset by ±0.3 mm in x
    s = n[n.method == m].dropna(subset=['r_mean'])
    mid = (s.bin_lo_mm + s.bin_hi_mm) / 2 + off
    d.errorbar(mid, s.r_mean, yerr=s.r_sd, fmt='-o', ms=3, capsize=2, color=COL[m], label=m)
d.axhline(0, color='k', lw=.6)
d.axvline(nn.nn_distance_median_mm.median(), color='#999999', ls='--', lw=.8)
d.set_ylim(-.06, .06)
d.set_xlabel('Geodesic distance (mm)')
d.set_ylabel('Noise correlation')
d.set_title('d  Noise correlation', loc='left', fontsize=9)
d.legend(fontsize=6.5, frameon=False)

fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'FigS_sampling_geometry.{ext}', dpi=300)

caption = (
    "FigS_sampling_geometry. O3 (column method, blue) versus O2-FS (normal projection, mri_vol2surf; vermillion) sampling "
    "geometry in 20 CN subjects, each method at its own native sampling points (O2-FS: all subject cortex vertices; "
    "O3: all valid fsaverage columns). "
    "(a) Exact distance from the depth-0 sample to the subject pial surface by |curvature| percentile bin within sign, "
    "sulcal (curv > 0, solid) and gyral (curv < 0, dashed) separately, O2-FS only. Thick lines with markers, median; "
    "thin lines, 95th percentile (shaded between). O3 endpoints lie on the pial surface by construction (all 0). "
    "(b) Fraction of samples in same-hemisphere cortical GM (solid), WM (dotted) and outside GM (dashed) on FreeSurfer "
    "ribbon.mgz labels, by depth. Containment near the boundaries is affected by the 1 mm voxel discretisation of the "
    "labels and is not used as an accuracy measure. "
    "(c) GM purity of a Gaussian-blurred (FWHM 2.12 mm, the measured effective resolution) ribbon GM indicator by depth; "
    "lines with markers, median; thin dashed lines, 5th and 95th percentiles. Grey bands mark the outer (20–35%) and "
    "inner (65–80%) depth-contrast bands. "
    "(d) Within-subject correlation of white noise sampled at depth 0.5 between ico4 node pairs, by 2 mm geodesic bin; "
    "points and bars, mean ± SD across the 20 subjects; the two methods are offset by ±0.3 mm along x for visibility. "
    "O2-FS uses the complete mri_vol2surf --trgsubject fsaverage workflow. Grey dashed line, median ico4 "
    "nearest-neighbour distance."
)
(OUT / 'FigS_sampling_geometry.caption.txt').write_text(caption + '\n')
print('saved')
