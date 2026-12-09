"""Fig 5a node-level PC1 map: ico4 node values shown on the fsaverage6 inflated surface, with node-level FDR marking.

Display only: each fsaverage6 vertex gets the barycentric (linear) interpolation of the three ico4 nodes of the
fsaverage4 sphere triangle that contains it (weights renormalised over finite nodes; no further smoothing).
Vertices outside fsaverage6 ?h.cortex.label = no data. Significance: node-level BH q (paper_negative_nodes/
node_flags.csv, PC1_q_BH_14061: two-sided bootstrap tail p, A8 amendment 3, BH over 4,687 × 3 tests), taken from
the nearest ico4 node; a face is significant if ≥ 2 of its vertices are. Lighting as in 5D.
Two versions: outline (thin line around q < 0.05) and translucent (q ≥ 0.05 faces faded). Supplementary 5C
(build_5c_maps.py) stays on ico4.
Run with nilearn available, e.g. /home/apps/ubuntu-22.04/anaconda3/bin/python.
"""
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel.freesurfer as fs
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from nilearn import plotting
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FS4, FS6 = Path('/home/apps/freesurfer/subjects/fsaverage4'), Path('/home/apps/freesurfer/subjects/fsaverage6')
VIEWS = [('lh', 'lateral'), ('lh', 'medial')]
CAMERA = {('lh', 'lateral'): -1, ('lh', 'medial'): 1, ('rh', 'lateral'): 1, ('rh', 'medial'): -1}
CMAP = mpl.colormaps['RdBu_r']
MISSING, BORDER = '#EEEEEE', '#333333'
LABEL = 'Δ55→75 (T equivalent)'
ROW = 'Overall level (PC1)'


def node_values():
    d = pd.read_csv(HERE / 'a8_node_delta_point.csv')
    f = pd.read_csv(HERE / 'paper_negative_nodes/node_flags.csv')
    p = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/task6_r7/t_layer/positions.csv')
    p = p.query('depth_index == 0').sort_values('node_position').reset_index(drop=True)
    assert len(d) == len(f) == len(p) == 4687 and np.array_equal(f.ico_node_id, p.ico_node_id)
    out = {}
    for hemi in ('lh', 'rh'):
        m = p.hemisphere.eq(hemi).to_numpy()
        val = np.full(2562, np.nan); q = np.full(2562, np.nan)
        ico = p.loc[m, 'ico_node_id'].to_numpy(int)
        val[ico] = d.loc[m, 'PC1_delta_T_equivalent'].to_numpy()
        q[ico] = f.loc[m, 'PC1_q_BH_14061'].to_numpy()
        out[hemi] = val, q
    return out


def interpolate(hemi, val, q):
    """fsaverage6 vertex values (barycentric on the fsaverage4 sphere) and q (nearest ico4 node with data)."""
    s4, f4 = fs.read_geometry(str(FS4 / 'surf' / f'{hemi}.sphere'))
    s6, _ = fs.read_geometry(str(FS6 / 'surf' / f'{hemi}.sphere'))
    u = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
    s4, s6 = u(s4), u(s6)
    inc = [[] for _ in range(len(s4))]
    for k, tri in enumerate(f4):
        for v in tri:
            inc[v].append(k)
    _, near = cKDTree(s4).query(s6, k=3)
    out = np.full(len(s6), np.nan)
    for i, p in enumerate(s6):
        done = False
        for v in near[i]:
            for k in inc[v]:
                a, b, c = s4[f4[k]]
                M = np.column_stack([a, b, c])
                w = np.linalg.solve(M, p)                  # ray from the centre through p hits the triangle plane
                if (w >= -1e-9).all():
                    w = w / w.sum()
                    x = val[f4[k]]; ok = np.isfinite(x)
                    if ok.any():
                        out[i] = (w[ok] * x[ok]).sum() / w[ok].sum()
                    done = True
                    break
            if done:
                break
        assert done, (hemi, i)
    have = np.flatnonzero(np.isfinite(q))
    qv = q[have[cKDTree(s4[have]).query(s6)[1]]]
    cortex = np.zeros(len(s6), bool)
    cortex[fs.read_label(str(FS6 / 'label' / f'{hemi}.cortex.label'))] = True
    out[~cortex] = np.nan; qv[~cortex] = np.nan
    return out, qv


def render(vals, vmax, mode, stem):
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'font.size': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(110 / 25.4, 52 / 25.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, .1], wspace=0, left=.07, right=.84, top=.92, bottom=.13)
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    for j, (hemi, view) in enumerate(VIEWS):
        coords, faces = fs.read_geometry(str(FS6 / 'surf' / f'{hemi}.inflated'))
        v, q = vals[hemi]
        tri = coords[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        fv = v[faces]; valid = np.isfinite(fv).all(1)
        fsig = (q[faces] < .05).sum(1) >= 2
        ax = fig.add_subplot(gs[0, j], projection='3d')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            plotting.plot_surf(str(FS6 / 'surf' / f'{hemi}.inflated'), hemi='left', view=view, axes=ax, figure=fig,
                               engine='matplotlib')
        coll = ax.collections[0]
        assert len(coll.get_facecolors()) == len(faces)
        col = np.tile(mpl.colors.to_rgba(MISSING), (len(faces), 1))
        col[valid] = CMAP(norm(np.clip(fv[valid].mean(1), -vmax, vmax)))
        if mode == 'translucent':
            fade = valid & ~fsig
            col[fade, :3] = .35 * col[fade, :3] + .65 * np.array(mpl.colors.to_rgb(MISSING))
        cam = CAMERA[(hemi, view)]
        shade = .82 + .18 * np.clip(nrm[:, 0] * cam, 0, 1)   # light shading, as in 5D
        col[:, :3] *= shade[:, None]
        coll.set_facecolors(col); coll.set_edgecolors(col); coll.set_rasterized(True)
        if mode == 'outline':
            e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
            fid = np.tile(np.arange(len(faces)), 3)
            o = np.lexsort((e[:, 1], e[:, 0])); e, fid = e[o], fid[o]
            same = np.all(e[1:] == e[:-1], axis=1)
            f1, f2 = fid[:-1][same], fid[1:][same]
            sel = (fsig[f1] != fsig[f2]) & valid[f1] & valid[f2] & (nrm[f1, 0] * cam > 0) & (nrm[f2, 0] * cam > 0)
            cen = tri.mean(1)
            lc = Line3DCollection(np.stack([cen[f1[sel]], cen[f2[sel]]], 1), colors=BORDER, linewidths=.35)
            ax.computed_zorder = False; coll.set_zorder(1); lc.set_zorder(5); lc.set_rasterized(True)
            ax.add_collection3d(lc)
        ax.set_box_aspect(None, zoom=1.45)
        ax.text2D(.5, 1.0, f'Left {view}', transform=ax.transAxes, ha='center', fontsize=6)
        if j == 0:
            ax.text2D(-.05, .5, ROW, transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=7)
    cax = fig.add_subplot(gs[0, 2]); pos = cax.get_position()
    cax.set_position([pos.x0, pos.y0 + pos.height * .15, pos.width * .5, pos.height * .7])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=CMAP, norm=norm, extend='both')
    cb.set_label(LABEL, fontsize=6); cb.ax.tick_params(labelsize=6, width=.5, length=2); cb.outline.set_linewidth(.5)
    handles = [mpl.patches.Patch(facecolor=MISSING, edgecolor='none')]
    names = ['No data']
    if mode == 'outline':
        handles.append(mpl.lines.Line2D([], [], color=BORDER, lw=.6)); names.append('Boundary of node-level q < 0.05')
    else:
        handles.append(mpl.patches.Patch(facecolor=(.35 * .84 + .65 * .933, .35 * .38 + .65 * .933, .35 * .33 + .65 * .933),
                                         edgecolor='none'))
        names.append('Faded: node-level q ≥ 0.05')
    fig.legend(handles, names, ncol=2, loc='lower center', bbox_to_anchor=(.45, .0), frameon=False, fontsize=6)
    for ext, kw in (('pdf', {}), ('png', {'dpi': 300})):
        fig.savefig(HERE / f'{stem}.{ext}', **kw)
    plt.close(fig)


def main():
    nodes = node_values()
    vals = {h: interpolate(h, *nodes[h]) for h in ('lh',)}
    allv = np.r_[nodes['lh'][0], nodes['rh'][0]]
    vmax = float(np.nanquantile(np.abs(allv), .98))   # same limit as the 5C per-PC version
    render(vals, vmax, 'outline', 'Fig5a_A8_PC1_node_map_fs6_outline')
    render(vals, vmax, 'translucent', 'Fig5a_A8_PC1_node_map_fs6_translucent')
    v, q = vals['lh']
    print('vmax', vmax, '| lh fs6 vertices with data', int(np.isfinite(v).sum()), '| share q<.05', float(np.nanmean(q < .05)))


if __name__ == '__main__':
    main()
