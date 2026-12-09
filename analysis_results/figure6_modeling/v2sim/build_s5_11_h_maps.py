"""S5-11 node maps: h (mid-depth basis A8) next to A8, PC1-PC3, left lateral and medial, fsaverage6 display.

Node-level inference for h exactly as A8 (paper_negative_nodes/analyze_a8_negative_nodes.py): two-sided bootstrap tail
p over the draws used at each node (support rule cells missing), BH over 4,687 x 3 tests; written to
outputs/v2_simulation/posthoc/h_middepth_a8/h_node_delta_bootstrap.csv.
Display as Fig 5a (build_fig5a_node_map.py: barycentric interpolation, outline at node-level q < 0.05, light shading);
colour limits per PC = A8 limits of Supplementary 5C (98th percentile of A8 |Δ| over nodes), used for both models.
Run with /home/apps/ubuntu-22.04/anaconda3/bin/python (nilearn).
"""
import sys
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel.freesurfer as fs
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from nilearn import plotting
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analysis_results.normative_pcan.aging_T import build_fig5a_node_map as f5a  # noqa: E402
from analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap import support_flags  # noqa: E402
from middepth_a8 import HO, N_DRAWS  # noqa: E402

A8 = f5a.HERE
FIG = Path(__file__).resolve().parents[2] / 'summary_notebook/figures'


def h_node_inference():
    with np.load(HO / 'point.npz') as z:
        point = z['delta_teq'].astype(float)
    draws = np.empty((N_DRAWS, 4687, 3))
    for d in range(N_DRAWS):
        with np.load(HO / f'draw_{d:04d}.npz') as z:
            draws[d] = z['delta_teq']
    flags = support_flags()
    for j in range(3):
        draws[..., j][flags] = np.nan
    n_used = np.isfinite(draws).sum(0)
    lower = (np.sum(draws <= 0, axis=0) + 1) / (n_used + 1)
    upper = (np.sum(draws >= 0, axis=0) + 1) / (n_used + 1)
    p = np.minimum(1, 2 * np.minimum(lower, upper))
    q = multipletests(p.ravel(), method='fdr_bh')[1].reshape(4687, 3)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    t = pd.DataFrame({'node_position': np.arange(4687)})
    for j in range(3):
        k = f'PC{j + 1}'
        t[f'{k}_delta_T_equivalent'] = point[:, j]; t[f'{k}_ci95_low'] = lo[:, j]; t[f'{k}_ci95_high'] = hi[:, j]
        t[f'{k}_n_draws_used'] = n_used[:, j]; t[f'{k}_p_bootstrap'] = p[:, j]; t[f'{k}_q_BH_14061'] = q[:, j]
    t.to_csv(HO / 'h_node_delta_bootstrap.csv', index=False)
    return t


def per_hemi(values, qvals):
    p = pd.read_csv(f5a.REPO / 'analysis_results/figure6_modeling/outputs/task6_r7/t_layer/positions.csv')
    p = p.query('depth_index == 0').sort_values('node_position').reset_index(drop=True)
    out = {}
    for hemi in ('lh', 'rh'):
        m = p.hemisphere.eq(hemi).to_numpy()
        ico = p.loc[m, 'ico_node_id'].to_numpy(int)
        v = np.full(2562, np.nan); q = np.full(2562, np.nan)
        v[ico] = values[m]; q[ico] = qvals[m]
        out[hemi] = v, q
    return out


def draw_surface(fig, spec, hemi, view, v, q, vmax):
    """Verbatim face colouring, shading and outline from build_fig5a_node_map.render (outline mode)."""
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    coords, faces = fs.read_geometry(str(f5a.FS6 / 'surf' / f'{hemi}.inflated'))
    tri = coords[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    fv = v[faces]; valid = np.isfinite(fv).all(1)
    fsig = (q[faces] < .05).sum(1) >= 2
    ax = fig.add_subplot(spec, projection='3d')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plotting.plot_surf(str(f5a.FS6 / 'surf' / f'{hemi}.inflated'), hemi='left', view=view, axes=ax, figure=fig,
                           engine='matplotlib')
    coll = ax.collections[0]
    col = np.tile(mpl.colors.to_rgba(f5a.MISSING), (len(faces), 1))
    col[valid] = f5a.CMAP(norm(np.clip(fv[valid].mean(1), -vmax, vmax)))
    cam = f5a.CAMERA[(hemi, view)]
    shade = .82 + .18 * np.clip(nrm[:, 0] * cam, 0, 1)
    col[:, :3] *= shade[:, None]
    coll.set_facecolors(col); coll.set_edgecolors(col); coll.set_rasterized(True)
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(faces)), 3)
    o = np.lexsort((e[:, 1], e[:, 0])); e, fid = e[o], fid[o]
    same = np.all(e[1:] == e[:-1], axis=1)
    f1, f2 = fid[:-1][same], fid[1:][same]
    sel = (fsig[f1] != fsig[f2]) & valid[f1] & valid[f2] & (nrm[f1, 0] * cam > 0) & (nrm[f2, 0] * cam > 0)
    cen = tri.mean(1)
    lc = Line3DCollection(np.stack([cen[f1[sel]], cen[f2[sel]]], 1), colors=f5a.BORDER, linewidths=.35)
    ax.computed_zorder = False; coll.set_zorder(1); lc.set_zorder(5); lc.set_rasterized(True)
    ax.add_collection3d(lc)
    ax.set_box_aspect(None, zoom=1.45)
    return ax, norm


def main():
    h = h_node_inference()
    a8 = pd.read_csv(A8 / 'a8_node_delta_point.csv')
    fl = pd.read_csv(A8 / 'paper_negative_nodes/node_flags.csv')
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'font.size': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, .12], wspace=0, hspace=.05, left=.05, right=.93, top=.92, bottom=.07)
    summary = []
    for j in range(3):
        k = f'PC{j + 1}'
        a8v = a8[f'{k}_delta_T_equivalent'].to_numpy()
        vmax = float(np.nanquantile(np.abs(a8v), .98))                 # A8 5C limit for this PC
        models = [('A8', a8v, fl[f'{k}_q_BH_14061'].to_numpy()),
                  ('h (interior depths)', h[f'{k}_delta_T_equivalent'].to_numpy(), h[f'{k}_q_BH_14061'].to_numpy())]
        for m, (name, vals, qs) in enumerate(models):
            node = per_hemi(vals, qs)
            v, q = f5a.interpolate('lh', *node['lh'])
            for c, view in enumerate(('lateral', 'medial')):
                ax, norm = draw_surface(fig, gs[j, 2 * m + c], 'lh', view, v, q, vmax)
                if j == 0:
                    ax.text2D(.5, 1.08, f'{name}\nleft {view}', transform=ax.transAxes, ha='center', fontsize=6)
                if m == 0 and c == 0:
                    ax.text2D(-.05, .5, ['Overall level (PC1)', 'Outer − inner (PC2)', 'Ends − middle (PC3)'][j],
                              transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=7)
            summary.append(dict(pc=k, model=name, vmax=vmax, n_nodes_q05=int(np.sum(qs < .05)), median_delta=float(np.nanmedian(vals)),
                                frac_nodes_above_vmax=float(np.mean(np.abs(vals) > vmax))))
        cax = fig.add_subplot(gs[j, 4]); pos = cax.get_position()
        cax.set_position([pos.x0, pos.y0 + pos.height * .15, pos.width * .4, pos.height * .7])
        cb = mpl.colorbar.ColorbarBase(cax, cmap=f5a.CMAP, norm=norm, extend='both')
        cb.ax.tick_params(labelsize=6, width=.5, length=2); cb.outline.set_linewidth(.5)
        if j == 1:
            cb.set_label(f5a.LABEL, fontsize=6)
    handles = [mpl.patches.Patch(facecolor=f5a.MISSING, edgecolor='none'), mpl.lines.Line2D([], [], color=f5a.BORDER, lw=.6)]
    fig.legend(handles, ['No data', 'Boundary of node-level q < 0.05'], ncol=2, loc='lower center', bbox_to_anchor=(.45, 0),
               frameon=False, fontsize=6)
    for ext, kw in (('pdf', {}), ('png', {'dpi': 300})):
        fig.savefig(FIG / f'FigS5_11_h_vs_A8_node_maps.{ext}', **kw)
    s = pd.DataFrame(summary)
    s.to_csv(FIG / 'FigS5_11_h_vs_A8_node_maps_data.csv', index=False)
    print(s.round(4).to_string())


if __name__ == '__main__':
    main()
