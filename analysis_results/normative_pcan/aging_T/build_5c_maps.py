"""Render A8 node point estimates with the Figure 5D surface layout."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel.freesurfer as fs
from nilearn import plotting
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SURF = Path('/home/apps/freesurfer/subjects/fsaverage4')
VIEWS = [('lh', 'lateral'), ('lh', 'medial'), ('rh', 'lateral'), ('rh', 'medial')]
MISSING = '#EEEEEE'
LABEL = 'Δ55→75 (T equivalent)'
CMAP = mpl.colormaps['RdBu_r'].copy()
MIN_PIECE = 3   # outline connected pieces of >= 3 nodes whose A8 95% CI is entirely < 0 (paper_negative_nodes)


def outline_nodes():
    """{pc index: {hemi: set of ico ids}} for negative-CI pieces with >= MIN_PIECE nodes."""
    cl = pd.read_csv(HERE / 'paper_negative_nodes/clusters.csv')
    fl = pd.read_csv(HERE / 'paper_negative_nodes/node_flags.csv').set_index('node_index')
    out = {k: {'lh': set(), 'rh': set()} for k in range(3)}
    for r in cl.loc[cl['size'] >= MIN_PIECE].itertuples():
        nodes = [int(n) for n in r.node_positions.split(',')]
        assert fl.loc[nodes, f'{r.pc}_negative_ci'].all()
        for n in nodes:
            out[int(r.pc[2]) - 1][fl.loc[n, 'hemisphere']].add(int(fl.loc[n, 'ico_node_id']))
    return out


def boundary_edges(faces, normals, nodes, cam):
    """Boundary of the one-ring patch around `nodes`, keeping edges whose patch face looks at the camera."""
    inside = np.isin(faces, list(nodes)).any(axis=1)
    edges = {}
    for f in np.flatnonzero(inside):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            e = tuple(sorted((faces[f, a], faces[f, b])))
            edges.setdefault(e, []).append(f)
    return [e for e, fs_ in edges.items() if len(fs_) == 1 and normals[fs_[0], 0] * cam > 0]


def inputs():
    d = pd.read_csv(HERE / 'a8_node_delta_point.csv')
    p = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/task6_r7/t_layer/positions.csv')
    p = p.query('depth_index == 0').sort_values('node_position').reset_index(drop=True)
    assert len(d) == len(p) == 4687 and np.array_equal(d.node_position, p.node_position)
    vals = {}
    for hemi in ('lh', 'rh'):
        vertices = fs.read_morph_data(SURF / 'surf' / f'{hemi}.sulc').size
        a = np.full((vertices, 3), np.nan)
        mask = p.hemisphere.eq(hemi).to_numpy()
        idx = p.loc[mask, 'ico_node_id'].to_numpy(int)
        a[idx] = d.loc[mask, [f'PC{i}_delta_T_equivalent' for i in (1, 2, 3)]].to_numpy()
        cortex = np.zeros(vertices, bool)
        cortex[fs.read_label(SURF / 'label' / f'{hemi}.cortex.label')] = True
        a[~cortex] = np.nan
        vals[hemi] = a
    return vals


def render(vals, limits, stem, outlines, pcs=(0, 1, 2), views=VIEWS, size_mm=(183, 122)):
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6,
                         'ytick.labelsize': 6, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(size_mm[0] / 25.4, size_mm[1] / 25.4))
    gs = fig.add_gridspec(len(pcs), len(views) + 1, width_ratios=[1] * len(views) + [.05 * len(VIEWS) / len(views)], wspace=0, hspace=0,
                          left=.07, right=.84, top=.95, bottom=.07)
    geo, coords = {}, {}
    for hemi in ('lh', 'rh'):
        coord, faces = fs.read_geometry(SURF / 'surf' / f'{hemi}.inflated')
        coords[hemi] = coord
        tri = coord[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        geo[hemi] = faces, normals
    camera = {('lh', 'lateral'): -1, ('lh', 'medial'): 1,
              ('rh', 'lateral'): 1, ('rh', 'medial'): -1}
    for row, pc in enumerate(pcs):
        vmax = limits[pc]
        norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        for j, (hemi, view) in enumerate(views):
            ax = fig.add_subplot(gs[row, j], projection='3d')
            plotting.plot_surf(str(SURF / 'surf' / f'{hemi}.inflated'),
                               hemi='left' if hemi == 'lh' else 'right', view=view,
                               axes=ax, figure=fig, engine='matplotlib')
            coll = ax.collections[0]
            faces, normals = geo[hemi]
            facevals = vals[hemi][faces, pc]
            valid = np.isfinite(facevals).all(axis=1)
            mean = np.zeros(len(faces))
            mean[valid] = facevals[valid].mean(axis=1)
            colors = np.tile(mpl.colors.to_rgba(MISSING), (len(faces), 1))
            colors[valid] = CMAP(norm(np.clip(mean[valid], -vmax, vmax)))
            shade = .82 + .18 * np.clip(normals[:, 0] * camera[(hemi, view)], 0, 1)
            colors[valid, :3] *= shade[valid, None]
            coll.set_facecolors(colors)
            coll.set_edgecolors(colors)
            coll.set_rasterized(True)
            ax.computed_zorder = False
            for a, b in boundary_edges(faces, normals, outlines[pc][hemi], camera[(hemi, view)]):
                xyz = coords[hemi][[a, b]]
                ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color='k', lw=.6, zorder=10)
            ax.set_box_aspect(None, zoom=1.45)
            if row == 0:
                ax.text2D(.5, 1, f"{'Left' if hemi == 'lh' else 'Right'} {view}",
                          transform=ax.transAxes, ha='center', fontsize=6)
            if j == 0:
                ax.text2D(-.05, .5, f'PC{pc+1}', transform=ax.transAxes,
                          rotation=90, va='center', ha='center', fontsize=7)
        cax = fig.add_subplot(gs[row, len(views)])
        pos = cax.get_position()
        cax.set_position([pos.x0, pos.y0 + pos.height * .15, pos.width, pos.height * .7])
        cb = mpl.colorbar.ColorbarBase(cax, cmap=CMAP, norm=norm, extend='both')
        cb.set_label(LABEL, fontsize=6)
        cb.ax.tick_params(labelsize=6, width=.5, length=2)
        cb.outline.set_linewidth(.5)
    handles, names = [mpl.patches.Patch(facecolor=MISSING, edgecolor='none')], ['No data']
    if any(outlines[pc][h] for pc in pcs for h in ('lh', 'rh')):
        handles.append(mpl.lines.Line2D([], [], color='k', lw=.6))
        names.append(f'95% CI < 0, ≥{MIN_PIECE} connected nodes')
    fig.legend(handles, names, ncol=2,
               loc='lower center', bbox_to_anchor=(.45, .005), frameon=False,
               fontsize=6)
    for ext, kwargs in (('pdf', {}), ('png', {'dpi': 300})):
        fig.savefig(HERE / f'{stem}.{ext}', **kwargs)
    plt.close(fig)


if __name__ == '__main__':
    values = inputs()
    maxima = [float(np.nanquantile(np.abs(np.r_[values['lh'][:, i], values['rh'][:, i]]), .98)) for i in range(3)]
    lines = outline_nodes()
    render(values, maxima, 'FigS_A8_5C_node_maps', lines)
    render(values, [.6] * 3, 'FigS_A8_5C_node_maps_common_0p6', lines)
    # Fig 5a node-level panel: PC1 only, left lateral and medial (the main-text views of 5a)
    render(values, maxima, 'Fig5a_A8_PC1_node_map_lh', lines, pcs=(0,), views=VIEWS[:2], size_mm=(110, 52))
    print('Per-PC limits:', maxima)
