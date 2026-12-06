"""Summaries and figures for the regional A8 PC1 age scale. Record: AGE_SCALE_2026-12-06.md.
Needs age_scale/point.npz and age_scale/draws/draw_0000..1999.npz (age_scale_bootstrap.py).
Run from repo root: python -m analysis_results.normative_pcan.aging_T.build_age_scale
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from analysis_results.figure6_modeling import depth_contrast_r9 as r9, v4z
from analysis_results.normative_pcan.aging_T.age_scale_bootstrap import labels
from analysis_results.normative_pcan.aging_T.build_5d_forest import ABBR, LOBE_ORDER, REGION_LOBE

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'analysis_results/summary_notebook'))
sys.path.insert(0, str(REPO / 'analysis_results/figure6_modeling/v2sim'))
sys.path.insert(0, str(REPO))
import paper1_plot_style as style  # noqa: E402
from qc.publication_style import CMAP_DIVERGING, PALETTE, heatmap_norm  # noqa: E402
from common import nodes  # noqa: E402

D = HERE / 'age_scale'
N_DRAWS = 2000
MARKED = ['posteriorcingulate', 'caudalanteriorcingulate', 'isthmuscingulate', 'insula', 'superiortemporal',
          'bankssts', 'entorhinal', 'parahippocampal', 'rostralmiddlefrontal']
SPARSE = 50.
YEARS = np.arange(35, 79)


def load():
    p = dict(np.load(D / 'point.npz', allow_pickle=True))
    keys = ('rate68', 'rate34', 'traj34')
    b = {k: np.empty((N_DRAWS,) + p[k].shape, 'f4') for k in keys}
    meta = []
    for i in range(N_DRAWS):
        with np.load(D / f'draws/draw_{i:04d}.npz', allow_pickle=True) as z:
            assert int(z['draw']) == i and np.array_equal(z['regions68'], p['regions68'])
            for k in keys:
                b[k][i] = z[k]
            meta.append((int(z['n_sd_fallback']), int(z['n_nonfinite_nodes']), int(z['n_wild_nodes']), int(z['n_low_support_nodes'])))
    return p, b, np.array(meta)


def summarize(names, grid, rate, boot):
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    peak_b = grid[np.nanargmax(boot, axis=2)]                   # draws x regions
    rows, yearly = [], []
    yi = np.searchsorted(grid, YEARS.astype(float))
    for r, name in enumerate(names):
        sig = lo[r, yi] > 0
        first = YEARS[np.argmax(sig)] if sig.any() else np.nan
        stays = bool(sig.any() and sig[np.argmax(sig):].all())
        pk = grid[np.argmax(rate[r])]
        rows.append(dict(region=name, first_sig_age=first, sig_through_78=stays,
                         peak_age=pk, peak_age_ci_low=np.percentile(peak_b[:, r], 2.5),
                         peak_age_ci_high=np.percentile(peak_b[:, r], 97.5),
                         peak_at_boundary=bool(pk in (grid[0], grid[-1])),
                         share_draws_peak_at_boundary=float(np.isin(peak_b[:, r], [grid[0], grid[-1]]).mean()),
                         peak_rate=rate[r].max(), rate_at_55=rate[r, np.searchsorted(grid, 55.)],
                         rate_at_75=rate[r, np.searchsorted(grid, 75.)]))
        for y, j in zip(YEARS, yi):
            yearly.append(dict(region=name, age=y, rate=rate[r, j], ci_low=lo[r, j], ci_high=hi[r, j]))
    return pd.DataFrame(rows), pd.DataFrame(yearly), lo, hi


def short(name):
    h, r = name.split('_', 1)
    return f'{ABBR[r]} {h[0].upper()}'


def heatmap(s68, p, order, stem, title):
    grid, rate = p['grid'], p['rate68']
    idx = [list(p['regions68']).index(n) for n in order]
    vmax = float(np.ceil(np.nanpercentile(np.abs(rate), 99) * 20) / 20)
    style.configure()
    fig, ax = plt.subplots(figsize=(120 / 25.4, 200 / 25.4))
    im = ax.imshow(rate[idx], aspect='auto', cmap=CMAP_DIVERGING, norm=heatmap_norm('signed', vmax=vmax),
                   extent=(grid[0] - .05, grid[-1] + .05, len(idx) - .5, -.5), interpolation='nearest')
    ax.axvspan(grid[0] - .05, SPARSE, color='white', alpha=.55, lw=0, zorder=2)
    ax.axvspan(grid[0] - .05, SPARSE, facecolor='none', edgecolor='.55', hatch='////', lw=0, zorder=3)
    ax.axvline(SPARSE, color='.3', lw=.6, ls='--', zorder=4)
    s = s68.set_index('region')
    for y, n in enumerate(order):
        if np.isfinite(s.loc[n, 'first_sig_age']):
            ax.plot([s.loc[n, 'first_sig_age']] * 2, [y - .42, y + .42], color='k', lw=.8, zorder=5)
        ax.plot(s.loc[n, 'peak_age'], y, 'o', ms=1.8, color='k', zorder=5)
    ax.set_yticks(range(len(order)), [short(n) for n in order], fontsize=4.3)
    for t, n in zip(ax.get_yticklabels(), order):
        if n.split('_', 1)[1] in MARKED:
            t.set_fontweight('bold'); t.set_color(PALETTE['red'])
            t.set_text('▸ ' + t.get_text())
    ax.set_yticklabels([t.get_text() for t in ax.get_yticklabels()])
    for t, n in zip(ax.get_yticklabels(), order):
        if n.split('_', 1)[1] in MARKED:
            t.set_fontweight('bold'); t.set_color(PALETTE['red'])
    if stem.endswith('lobe'):
        lobes = [REGION_LOBE[n.split('_', 1)[1]] for n in order]
        for y in range(1, len(order)):
            if lobes[y] != lobes[y - 1]:
                ax.axhline(y - .5, color='k', lw=.5, zorder=4)
        for lobe in LOBE_ORDER:
            ys = [y for y, l in enumerate(lobes) if l == lobe]
            ax.text(1.01, np.mean(ys), lobe, transform=ax.get_yaxis_transform(), rotation=-90,
                    va='center', ha='left', fontsize=5.5)
    ax.text((grid[0] + SPARSE) / 2, -1.2, 'few participants', ha='center', va='bottom', fontsize=5, style='italic')
    ax.set_xlabel('Age (years)')
    ax.set_title(title, fontsize=7, pad=10)
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.025, pad=.05, aspect=40)
    cb.set_label('PC1 rate (T-equivalent per decade)', fontsize=6)
    fig.subplots_adjust(left=.13, right=.93, top=.95, bottom=.09)
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def region_contrast():
    """Per participant, per bilateral DK region: depth contrast C, ribbon MD R, thickness (R9 node mask)."""
    c = v4z.cohort(False)
    keep = nodes().in_mask.to_numpy(bool)
    _, bil = labels()
    y = c['y'].astype(float)
    yy = np.where(np.isfinite(y).all(-1, keepdims=True), y, np.nan)
    o, i, R = r9.contrast(yy, r9.OUTER, r9.INNER)
    C, R = (o - i) * r9.UNIT, R * r9.UNIT
    out = {}
    for reg in MARKED:
        m = keep & (bil == reg)
        with np.errstate(invalid='ignore'), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            out[reg] = pd.DataFrame(dict(age=c['age'], sex=c['sex'], C=np.nanmean(C[:, m], 1),
                                         R=np.nanmean(R[:, m], 1), thick=np.nanmean(c['thick'][:, m], 1)))
    return out, v4z.spline_knots(c['age'])


def ols_curve(df, extra, knots, grid):
    df = df.dropna()
    S = v4z.natural_spline(df.age.to_numpy(), knots)
    cov = [(df.sex == 2).astype(float).to_numpy()] + [df[e].to_numpy() for e in extra]
    X = np.c_[np.ones(len(df)), S, *cov]
    beta, *_ = np.linalg.lstsq(X, df.C.to_numpy(), rcond=None)
    res = df.C.to_numpy() - X @ beta
    s2 = res @ res / (len(df) - X.shape[1])
    V = s2 * np.linalg.inv(X.T @ X)
    G = np.c_[np.ones(len(grid)), v4z.natural_spline(grid, knots), np.full(len(grid), .5),
              *[np.full(len(grid), df[e].mean()) for e in extra]]
    fit = G @ beta
    se = np.sqrt(np.einsum('ij,jk,ik->i', G, V, G))
    return fit, fit - 1.96 * se, fit + 1.96 * se, len(df)


def centile_bands(age, score, mean_at_age, knots):
    """Gaussian bands from residuals: OLS of log(res^2) on [1, ns(age)], log-chi2_1 bias corrected."""
    ok = np.isfinite(score) & np.isfinite(mean_at_age)
    res = score[ok] - mean_at_age[ok]
    X = np.c_[np.ones(ok.sum()), v4z.natural_spline(age[ok], knots)]
    g, *_ = np.linalg.lstsq(X, np.log(res ** 2 + 1e-12), rcond=None)
    return lambda a: np.sqrt(np.exp(np.c_[np.ones(len(a)), v4z.natural_spline(a, knots)] @ g + 1.2704))


def trajectories(p, b, lo34, hi34):
    grid = p['grid']; names = list(p['regions34'])
    contrast, knots = region_contrast()
    age = p['age']
    style.configure()
    fig = plt.figure(figsize=(183 / 25.4, 235 / 25.4))
    outer = fig.add_gridspec(3, 3, hspace=.42, wspace=.36, left=.07, right=.99, top=.96, bottom=.05)
    for k, reg in enumerate(MARKED):
        r = names.index(reg)
        sub = outer[k // 3, k % 3].subgridspec(3, 1, hspace=.12, height_ratios=[1.25, 1, 1])
        a1, a2, a3 = (fig.add_subplot(sub[j]) for j in range(3))
        mean = p['traj34'][r]
        sd = centile_bands(age, p['subj34'][:, r], np.interp(age, grid, mean, left=np.nan), knots)(grid)
        # Participants below 35 y fall outside the curve grid; their residuals are not used for the bands.
        for q, al in ((.05, .18), (.25, .32)):
            z = norm.ppf(1 - q)
            a1.fill_between(grid, mean - z * sd, mean + z * sd, color=PALETTE['light_blue'], alpha=al, lw=0)
        a1.plot(grid, mean, color=PALETTE['blue'], lw=1.1)
        a1.plot(age, p['subj34'][:, r], 'o', ms=1.3, color='.35', alpha=.55, mew=0)
        a2.fill_between(grid, lo34[r], hi34[r], color=PALETTE['blue'], alpha=.2, lw=0)
        a2.plot(grid, p['rate34'][r], color=PALETTE['blue'], lw=1.1)
        a2.axhline(0, color='.4', lw=.5, ls='--')
        df = contrast[reg]
        a3.plot(df.age, df.C, 'o', ms=1.3, color='.35', alpha=.55, mew=0)
        for model, extra, col in (('A', ['thick'], PALETTE['orange']), ('B', ['thick', 'R'], PALETTE['red'])):
            f, l, h, n = ols_curve(df, extra, knots, grid)
            a3.fill_between(grid, l, h, color=col, alpha=.18, lw=0)
            a3.plot(grid, f, color=col, lw=1, label=f'model {model}')
        for ax in (a1, a2, a3):
            ax.set_xlim(28, 79)
            ax.axvspan(28, SPARSE, color='.5', alpha=.09, lw=0)
            ax.axvline(SPARSE, color='.5', lw=.4, ls=':')
            ax.tick_params(labelsize=5)
        for ax in (a1, a2):
            ax.tick_params(labelbottom=False)
        a1.set_title(ABBR[reg] if reg != 'insula' else 'Insula', fontsize=7, fontweight='bold')
        a3.set_xlabel('Age (years)', fontsize=6)
        if k % 3 == 0:
            a1.set_ylabel('PC1 (T-eq.)', fontsize=5.5)
            a2.set_ylabel('Rate (T-eq./dec.)', fontsize=5.5)
            a3.set_ylabel('Depth contrast\n(10⁻³ mm²/s)', fontsize=5.5)
        if k == 0:
            a3.legend(fontsize=5, frameon=True, framealpha=.9, edgecolor='.8', handlelength=1.4, loc='upper left')
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'FigS_age_scale_trajectories.{ext}', dpi=300)
    plt.close(fig)


def main():
    p, b, meta = load()
    grid = p['grid']
    s68, y68, _, _ = summarize(p['regions68'], grid, p['rate68'], b['rate68'])
    s34, y34, lo34, hi34 = summarize(p['regions34'], grid, p['rate34'], b['rate34'])
    s68.to_csv(D / 'region68_summary.csv', index=False); y68.to_csv(D / 'region68_rate_by_year.csv', index=False)
    s34.to_csv(D / 'region34_summary.csv', index=False); y34.to_csv(D / 'region34_rate_by_year.csv', index=False)
    names = list(p['regions68'])
    lobe_order = sorted(names, key=lambda n: (LOBE_ORDER.index(REGION_LOBE[n.split('_', 1)[1]]),
                                              n.split('_', 1)[1], n))
    s = s68.set_index('region')
    peak_order = sorted(names, key=lambda n: (s.loc[n, 'peak_age'], -s.loc[n, 'peak_rate']))
    heatmap(s68, p, lobe_order, 'FigS_age_scale_heatmap_lobe', 'PC1 rate of change by region — ordered by lobe')
    heatmap(s68, p, peak_order, 'FigS_age_scale_heatmap_peak', 'PC1 rate of change by region — ordered by peak-rate age')
    trajectories(p, b, lo34, hi34)
    (D / 'run_metadata.json').write_text(json.dumps({
        'record': 'AGE_SCALE_2026-12-06.md', 'n_draws': N_DRAWS,
        'draws_with_sd_fallback': int((meta[:, 0] > 0).sum()), 'sd_fallback_cells_total': int(meta[:, 0].sum()),
        'draws_with_nonfinite_nodes': int((meta[:, 1] > 0).sum()), 'nonfinite_nodes_max': int(meta[:, 1].max()),
        'support_rule': 'A8 amendment 3, min distinct young = 4', 'draws_with_low_support_nodes': int((meta[:, 3] > 0).sum()),
        'low_support_node_cells_total': int(meta[:, 3].sum()),
        'remaining_abs_teq_gt20_nodes_total': int(meta[:, 2].sum()),
        'n_cn': int(len(p['age'])), 'n_cn_below_50': int((p['age'] < 50).sum()),
        'n_cn_below_35': int((p['age'] < 35).sum())}, indent=1))


if __name__ == '__main__':
    main()
