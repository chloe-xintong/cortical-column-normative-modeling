"""Build paper1_results_summary.ipynb in the revised paper structure.

Read-only: every cell reads saved outputs; no analysis is rerun. Plotting code for
original figures is migrated from the original scripts (named in each cell) and
adapted only to the Paper 1 figure specification (size, font, line, axis, labels).
Colors come from qc/publication_style.py and are unchanged.

Run:  python build_paper1_notebook.py   (then execute the notebook with the
      cortical_trajectory_analysis kernel, which has nilearn).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = []


def md(text, **meta):
    cells.append({'cell_type': 'markdown', 'metadata': meta, 'source': text.strip('\n').splitlines(True)})


def code(text, **meta):
    cells.append({'cell_type': 'code', 'metadata': meta, 'execution_count': None, 'outputs': [],
                  'source': text.strip('\n').splitlines(True)})


def panel(pid, title, content, source, status, place, method, caption):
    """Markdown header + caption draft for one panel."""
    md(f'''### {pid} · {title}

| 项目 | 内容 |
|---|---|
| 内容 | {content} |
| 来源 | {source} |
| 方法 | {method} |
| 状态 | **{status}** |
| 位置 | {place} |

**Caption draft (EN):** {caption}
''')


# =============================================================== header
md('''
# Paper 1 results summary (结果汇总)

按新的文章结构排列（第 1–7 节）。所有单元格**只读已有输出**，不重新计算。

- **作图规范**：`Paper 1 论文作图要求`（尺寸、Arial、7/6 pt、线宽、坐标轴、点 + 95% CI、脑图视角顺序、导出格式）。颜色沿用 `qc/publication_style.py`，未改动。
- **旧图**：作图代码从原脚本迁移到单元格里（每个单元格注明原脚本），只改了尺寸、字号、线宽、标题和输出路径；计算部分没有迁移，直接读原脚本保存的表。
- **调整方法**：改单元格里的参数（`make_figure(...)` 或 `subplots(...)` 的宽高、坐标范围、标签等），重新运行该单元格即可，会覆盖 `figures/` 里的 PDF / SVG / PNG。
- **文件命名**：`S{面板号}_{原图或NEW}_{简称}`，例如 `S1B_Fig2C_registration_qc.pdf`；每张图另存 `_data.csv`（作图数据）和 `_sources.json`（源文件路径、提交号）。
- **PC2 符号**：统一为“正值 = 外层 MD 高于内层”（positive = higher MD in outer than inner cortex）。PCA-N 原始载荷的 PC2 外层为负，作图时乘 −1，已在相应单元格注明。
- **状态**：最终 / 初步 / 待完成；**位置**：正文 / 补充 / 待定。
- 内核：`cortical_trajectory_analysis`（需要 nilearn）。如果出现奇怪的报错，先 Restart Kernel 再 Run All，避免旧变量残留。
''')

# =============================================================== setup
code(r'''
# ---- Setup: paths, Paper 1 figure style, export helpers ----
from pathlib import Path
from datetime import datetime, timezone
import json, re, subprocess, sys, warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, MaxNLocator
from IPython.display import display, Markdown
import nibabel.freesurfer.io as fsio
from nilearn.plotting import plot_surf_stat_map

HERE = Path.cwd()
ROOT = HERE.parents[1]                      # repository root
sys.path.insert(0, str(ROOT))
# Colors and shared violin helper are taken unchanged from the original style module.
from qc.publication_style import (PALETTE, PROFILE_STYLES, REGION_STYLES, COMPARISON_COLORS,
                                  VIOLIN_STYLE, CMAP_DIVERGING, CMAP_SEQUENTIAL, subject_violin)

FIG = HERE / 'figures'; FIG.mkdir(exist_ok=True)

# ---- Source locations (read-only) ----
X = Path('/mnt/newStor/paros/paros_WORK/xintong')
AR = ROOT / 'analysis_results'
F2 = X / 'results/qc/template_registration_comparison'
F2FULL = F2 / 'figure2_full_cohort_fsaverage'
F2METHOD = F2 / 'figure2_method_comparison_fsaverage'
F3 = X / 'results/figure3_depth_thickness_coverage95'
F4 = X / 'result/cortical_trajectory_analysis/analysis_results/figure4/outputs/coverage95_pass_313'
F4_MATCHED = ROOT / 'results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15/acquisition_null_matched_fwhm/cohort'
F6 = AR / 'figure6_modeling/outputs'
PN = F6 / 'pca_n'
NPC = AR / 'normative_pcan'
FSAVERAGE = Path('/home/apps/freesurfer/subjects/fsaverage')
FSAVERAGE4 = Path('/home/apps/freesurfer/subjects/fsaverage4')

# ---- Figure specification (sections 1, 2, 4, 5, 9 of the figure requirements) ----
JOURNAL = 'nature'          # switch to 'elsevier' once the journal is fixed (widths + panel-label case)
MM = 1 / 25.4
WIDTH_MM = {'nature': {'single': 89, 'medium': 128, 'double': 183},
            'elsevier': {'single': 90, 'medium': 140, 'double': 190}}
INK = '#333333'             # text/axis color from qc/publication_style.py
REF = dict(color='0.55', lw=.5, ls='--', zorder=1)          # 0 / reference lines
MS = 3.5                    # marker diameter (pt)
# PC colours (Okabe–Ito, colour-blind safe), used for PC1–PC3 throughout the notebook
PC_STYLE = {'PC1': dict(color='#0072B2', ls='-', marker='o'),
            'PC2': dict(color='#E69F00', ls='-', marker='o'),
            'PC3': dict(color='#009E73', ls='-', marker='o')}
DEPTH_BANDS = {'Outer band': (4 / 20, 7 / 20), 'Inner band': (13 / 20, 16 / 20)}   # R9 original depth-contrast bands
PV_RANGE = (0, .10)                                                                 # depth range where partial volume acts (V2, 5F)


def draw_loadings(ax, b, v, pc_sign):
    """PCA-N loadings: straight lines through the 21 depth values (small points), shaded depth-contrast bands and
    partial-volume range, direct labels (component, variance explained) at the line ends; no legend box."""
    depth = b.depth_index / b.depth_index.max()
    ax.axvspan(*PV_RANGE, color='0.80', alpha=.5, lw=0, zorder=0)
    for lo, hi in DEPTH_BANDS.values():
        ax.axvspan(lo, hi, color='0.90', lw=0, zorder=0)
    ytop = 1.0
    ax.text(np.mean(PV_RANGE), ytop, 'PV', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5.5, color='0.35')
    for name, (lo, hi) in DEPTH_BANDS.items():
        ax.text((lo + hi) / 2, ytop, name.split()[0], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5.5, color='0.35')
    vf = dict(zip(v.component, v.variance_fraction))
    ends = {}
    for pc, st in PC_STYLE.items():
        y = pc_sign[pc] * b[pc].to_numpy()
        ax.plot(depth, y, color=st['color'], ls=st['ls'], lw=1, marker='o', ms=1.6, mew=0, zorder=3)
        ends[pc] = y[-1]
    # direct labels at the right end, nudged apart
    order = sorted(ends, key=ends.get); pos = {}
    for k, pc in enumerate(order):
        pos[pc] = ends[pc] if k == 0 else max(ends[pc], pos[order[k - 1]] + .06)
    for pc in ends:
        ax.text(1.02, pos[pc], f'{pc} ({100 * vf[int(pc[-1])]:.1f}%)', color=PC_STYLE[pc]['color'], va='center', ha='left',
                fontsize=6, transform=ax.transData, clip_on=False)
    ref_line(ax)
    ax.set(xlim=(0, 1), xlabel=DEPTH_LABEL, ylabel='Loading')
BAND_STYLE = {'outer': dict(color=PALETTE['red'], ls='-', marker='o'),
              'middle': dict(color=PALETTE['gray'], ls='-', marker='o'),
              'inner': dict(color=PALETTE['blue'], ls='-', marker='o')}
DEPTH_LABEL = 'Relative depth (0 = pial, 1 = white)'
PC2_NOTE = 'PC2: positive = higher MD in outer than inner cortex.'

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Nimbus Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold',
    'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'legend.frameon': False, 'legend.handlelength': 1.8,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.linewidth': .5, 'lines.linewidth': .75, 'lines.markersize': MS, 'lines.markeredgewidth': .5,
    'patch.linewidth': .5, 'errorbar.capsize': 0,
    'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'axes.prop_cycle': mpl.cycler(color=[PALETTE[k] for k in ('blue', 'orange', 'light_blue', 'gray')]),
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})
for _w in ('findfont', 'Glyph'):
    warnings.filterwarnings('ignore', message=f'.*{_w}.*')


def make_figure(width='double', height_mm=60, **kw):
    """Figure at final print size. width: 'single' | 'medium' | 'double' | number (mm)."""
    if height_mm > 240:
        raise ValueError('height > 240 mm')
    w = WIDTH_MM[JOURNAL][width] if isinstance(width, str) else width
    kw.setdefault('layout', 'constrained')
    return plt.figure(figsize=(w * MM, height_mm * MM), **kw)


def subplots(width='double', height_mm=60, nrows=1, ncols=1, **kw):
    fig = make_figure(width, height_mm)
    axes = fig.subplots(nrows, ncols, squeeze=False, **kw)
    return fig, axes.ravel()


def panel_labels(fig, axes, letters=None):
    """Bold 8 pt labels at the top-left of each panel, snapped to shared grid lines."""
    letters = letters or ('abcdefghijklmnopqrstuvwxyz' if JOURNAL == 'nature' else 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    boxes = [inv.transform(ax.get_tightbbox().get_points()) for ax in axes]
    xs = [b[0, 0] for b in boxes]; ys = [b[1, 1] for b in boxes]
    col = [round(ax.get_position().x0, 1) for ax in axes]; row = [round(ax.get_position().y1, 1) for ax in axes]
    for i, ax in enumerate(axes):
        x = min(x for x, c in zip(xs, col) if c == col[i]); y = max(y for y, r in zip(ys, row) if r == row[i])
        fig.text(x, y, letters[i], fontsize=8, fontweight='bold', ha='left', va='bottom')
    fig.set_layout_engine('none')


def ref_line(ax, value=0, axis='h'):
    (ax.axhline if axis == 'h' else ax.axvline)(value, **REF)


ERR_LW = 1.0      # error-bar line width (pt)
CAP = 2.0         # cap length (pt)
def point_ci(ax, x, y, lo=None, hi=None, color=INK, horizontal=False, open_marker=True, marker='o', **kw):
    """Open circle + 95% CI with short caps."""
    err = None if lo is None else np.abs(np.vstack([np.subtract(y if not horizontal else x, lo), np.subtract(hi, y if not horizontal else x)]))
    style = dict(fmt=marker, color=color, ecolor=color, elinewidth=ERR_LW, capsize=CAP, capthick=ERR_LW,
                 markersize=MS + .5, markeredgewidth=ERR_LW, mec=color, mfc='white' if open_marker else color, zorder=3)
    style.update(kw)
    if horizontal:
        return ax.errorbar(x, y, xerr=err, **style)
    return ax.errorbar(x, y, yerr=err, **style)


def thin_lines(ax, lw=.5):
    """Violin/box artists drawn by subject_violin: outlines to spec line widths."""
    for a in list(ax.collections) + list(ax.patches): a.set_linewidth(lw)
    for ln in ax.lines: ln.set_linewidth(min(ln.get_linewidth(), .75)); ln.set_markersize(min(ln.get_markersize(), 2))


def sci_axis(ax, axis='y', power=-3):
    """Write MD-like axes as ×10^power with the factor moved into the label."""
    f = ScalarFormatter(useMathText=True); f.set_powerlimits((power, power))
    (ax.yaxis if axis == 'y' else ax.xaxis).set_major_formatter(f)


# ---- Brain surfaces: fsaverage inflated, fixed view order, gray medial wall / invalid nodes ----
VIEWS = [('lh', 'lateral'), ('lh', 'medial'), ('rh', 'lateral'), ('rh', 'medial')]
_MESH = {}

def _mesh(surf_dir, hemi):
    key = (str(surf_dir), hemi)
    if key not in _MESH:
        _MESH[key] = fsio.read_geometry(Path(surf_dir) / 'surf' / f'{hemi}.inflated')
    return _MESH[key]


def brain_row(fig, cells, maps, vmin, vmax, cmap, surf_dir=FSAVERAGE, zoom=1.6):
    """Draw LH lateral, LH medial, RH lateral, RH medial into 4 gridspec cells.
    maps: {'lh': array, 'rh': array}; NaN = medial wall / invalid (uniform gray). Values outside
    [vmin, vmax] saturate at the colormap ends."""
    cmap = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap.copy()
    axes = []
    for cell, (hemi, view) in zip(cells, VIEWS):
        ax = fig.add_subplot(cell, projection='3d')
        values = np.clip(np.asarray(maps[hemi], float), vmin, vmax)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            plot_surf_stat_map(_mesh(surf_dir, hemi), values, hemi='left' if hemi == 'lh' else 'right', view=view,
                               bg_map=None, cmap=cmap, vmin=vmin, vmax=vmax, symmetric_cbar=False,
                               colorbar=False, axes=ax, figure=fig, engine='matplotlib')
        ax.set_box_aspect(None, zoom=zoom)
        for c in ax.collections:
            c.set_rasterized(True); c.set_edgecolor('face')   # no mesh lines on large (fsaverage4) faces
        axes.append(ax)
    return axes


def brain_colorbar(fig, cax, vmin, vmax, cmap, label, orientation='vertical', shrink=.75):
    pos = cax.get_position()      # shorten the colorbar so stacked bars never touch
    cax.set_position([pos.x0, pos.y0 + pos.height * (1 - shrink) / 2, pos.width, pos.height * shrink])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap=cmap), cax=cax,
                      orientation=orientation)
    cb.set_label(label); cb.outline.set_linewidth(.5); cb.ax.tick_params(width=.5, length=2)
    return cb


# PCA-N surface style (copied from figure6_modeling/pca_n_notebook/paper_style.py::surface_figure):
# RdBu_r, sulcal-depth background, nilearn default rendering, one colorbar per row with saturation arrows.
PCAN_CMAP = mpl.colormaps['RdBu_r'].copy(); PCAN_CMAP.set_bad(PALETTE['missing'])


def pcan_surface_rows(rows, metadata, vmaxes, cbar_label, height_mm=82, zoom=1.45):
    """rows: [(label, node values)], metadata: hemisphere / ico_node_id per node (fsaverage4),
    vmaxes: {label: symmetric limit}. Returns the figure (LH lat, LH med, RH lat, RH med)."""
    import nibabel.freesurfer as fs
    from nilearn import plotting
    surf = FSAVERAGE4 / 'surf'
    fig = make_figure('double', height_mm, layout=None)
    gs = fig.add_gridspec(len(rows), 5, width_ratios=[1, 1, 1, 1, .05], wspace=0, hspace=0, left=.05, right=.92, top=.95, bottom=.02)
    for i, (label, vals) in enumerate(rows):
        vmax = vmaxes[label]; vals = np.asarray(vals)
        for j, (hemi, view) in enumerate(VIEWS):
            ax = fig.add_subplot(gs[i, j], projection='3d')
            sulc = fs.read_morph_data(surf / f'{hemi}.sulc')
            data = np.full(len(sulc), np.nan)
            mask = metadata.hemisphere.eq(hemi).to_numpy()
            data[metadata.loc[mask, 'ico_node_id'].to_numpy(int)] = vals[mask]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                plotting.plot_surf_stat_map(str(surf / f'{hemi}.inflated'), np.nan_to_num(data),
                                            hemi='left' if hemi == 'lh' else 'right', view=view, bg_map=sulc,
                                            cmap=PCAN_CMAP, vmax=vmax, vmin=-vmax, threshold=1e-12, symmetric_cbar=True,
                                            colorbar=False, axes=ax, figure=fig)
            ax.set_box_aspect(None, zoom=zoom)
            for coll in ax.collections: coll.set_rasterized(True)
            if i == 0:
                ax.text2D(.5, 1.0, f"{'Left' if hemi == 'lh' else 'Right'} {view}",
                          transform=ax.transAxes, ha='center', fontsize=6)
            if j == 0:
                ax.text2D(-.05, .5, label, transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=7)
        cax = fig.add_subplot(gs[i, 4]); pos = cax.get_position()
        cax.set_position([pos.x0, pos.y0 + pos.height * .15, pos.width, pos.height * .7])
        cb = mpl.colorbar.ColorbarBase(cax, cmap=PCAN_CMAP, norm=mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
                                       orientation='vertical', extend='both')
        cb.set_label(cbar_label, fontsize=6); cb.ax.tick_params(labelsize=6, width=.5, length=2); cb.outline.set_linewidth(.5)
    return fig


SIG_CMAP = mpl.colors.LinearSegmentedColormap.from_list('magma_r_trunc', mpl.colormaps['magma_r'](np.linspace(.15, .95, 256)))  # lightest segment removed
NONSIG_GRAY, NODATA_COLOR, BORDER = '#BDBDBD', '#EEEEEE', '#555555'


FSAVERAGE6 = Path('/home/apps/freesurfer/subjects/fsaverage6')


def region_sig_rows(rows, vmax, cbar_label, views=VIEWS, width='double', height_mm=82, zoom=1.45, surf_dir=FSAVERAGE6):
    """DK region maps on the fsaverage6 inflated surface. rows: [(label, {'lh_<dk name>': Δ or NaN})], NaN = not
    significant. Each DK region's value is assigned to all its ?h.aparc.annot vertices; vertices outside ?h.cortex.label
    or in regions absent from the table = no data. Significant: sequential colormap (0..vmax), light shading;
    not significant: flat mid gray; no data: white. Thin black borders follow the annotation boundaries."""
    import nibabel.freesurfer as fs
    from nilearn import plotting
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    fig = make_figure(width, height_mm, layout=None)
    nv = len(views)
    gs = fig.add_gridspec(len(rows), nv + 1, width_ratios=[1] * nv + [.05 * 4 / nv], wspace=0, hspace=0, left=.07, right=.84, top=.95, bottom=.02)
    norm = mpl.colors.Normalize(0, vmax)
    camera = {('lh', 'lateral'): -1, ('lh', 'medial'): 1, ('rh', 'lateral'): 1, ('rh', 'medial'): -1}
    geo = {}
    for hemi in ('lh', 'rh'):
        coords, faces = fs.read_geometry(str(surf_dir / 'surf' / f'{hemi}.inflated'))
        lab, _, names = fs.read_annot(str(surf_dir / 'label' / f'{hemi}.aparc.annot'))
        cortex = np.zeros(len(coords), bool); cortex[fs.read_label(str(surf_dir / 'label' / f'{hemi}.cortex.label'))] = True
        vname = np.array([f'{hemi}_{names[k].decode()}' if (k >= 0 and c) else '' for k, c in zip(lab, cortex)], dtype=object)
        # face region = majority vertex label (ties: first vertex)
        fv = vname[faces]
        fname = np.where(fv[:, 1] == fv[:, 2], fv[:, 1], fv[:, 0])
        tri = coords[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        # boundary edges: annotation label differs across the edge's two vertices; segment joins the two adjacent face centroids
        e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        fid = np.tile(np.arange(len(faces)), 3)
        order = np.lexsort((e[:, 1], e[:, 0])); e, fid = e[order], fid[order]
        same = np.all(e[1:] == e[:-1], axis=1)
        f1, f2, ed = fid[:-1][same], fid[1:][same], e[:-1][same]
        bnd = vname[ed[:, 0]] != vname[ed[:, 1]]
        cen = tri.mean(axis=1)
        geo[hemi] = dict(coords=coords, faces=faces, fname=fname, nrm=nrm, f1=f1[bnd], f2=f2[bnd],
                         seg=np.stack([cen[f1[bnd]], cen[f2[bnd]]], axis=1))
    for i, (label, regval) in enumerate(rows):
        for j, (hemi, view) in enumerate(views):
            g = geo[hemi]; cam = camera[(hemi, view)]
            ax = fig.add_subplot(gs[i, j], projection='3d')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                plotting.plot_surf(str(surf_dir / 'surf' / f'{hemi}.inflated'), hemi='left' if hemi == 'lh' else 'right',
                                   view=view, axes=ax, figure=fig, engine='matplotlib')
            coll = ax.collections[0]
            assert len(coll.get_facecolors()) == len(g['faces'])
            known = np.array([n in regval for n in g['fname']])
            fval = np.array([regval.get(n, np.nan) for n in g['fname']], float)
            sig = np.isfinite(fval)
            shade = .82 + .18 * np.clip(g['nrm'][:, 0] * cam, 0, 1)
            col = np.tile(mpl.colors.to_rgba(NODATA_COLOR), (len(fval), 1))
            col[known] = mpl.colors.to_rgba(NONSIG_GRAY)
            col[sig] = SIG_CMAP(norm(fval[sig])); col[:, :3] *= shade[:, None]   # light shading on the whole surface
            coll.set_facecolors(col); coll.set_edgecolors(col); coll.set_rasterized(True)
            vis = (g['nrm'][g['f1'], 0] * cam > 0) & (g['nrm'][g['f2'], 0] * cam > 0)
            show = vis & (sig[g['f1']] | sig[g['f2']])
            lc = Line3DCollection(g['seg'][show], colors=BORDER, linewidths=.3)
            ax.computed_zorder = False; coll.set_zorder(1)
            lc.set_zorder(5); lc.set_rasterized(True); ax.add_collection3d(lc)
            ax.set_box_aspect(None, zoom=zoom)
            if i == 0:
                ax.text2D(.5, 1.0, f"{'Left' if hemi == 'lh' else 'Right'} {view}",
                          transform=ax.transAxes, ha='center', fontsize=6)
            if j == 0:
                ax.text2D(-.05, .5, label, transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=7)
    cax = fig.add_subplot(gs[:, nv]); pos = cax.get_position()
    cax.set_position([pos.x0, pos.y0 + pos.height * .35, pos.width, pos.height * .5])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=SIG_CMAP, norm=norm, orientation='vertical')
    cb.set_label(cbar_label, fontsize=6); cb.ax.tick_params(labelsize=6, width=.5, length=2); cb.outline.set_linewidth(.5)
    handles = [mpl.patches.Patch(facecolor=NONSIG_GRAY, edgecolor='none', label='q ≥ 0.05'),
               mpl.patches.Patch(facecolor=NODATA_COLOR, edgecolor='none', label='Medial wall / no data')]
    cpos = cax.get_position()
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(cpos.x0 - .01, cpos.y0 - .04), fontsize=6, frameon=False,
               handlelength=1.2, ncol=1)
    return fig


def ico4_maps(values, nodes):
    """Place ico4 node values (rows of `nodes`: hemisphere, ico_node_id) on fsaverage4 vertices."""
    out = {}
    for h in ('lh', 'rh'):
        arr = np.full(len(_mesh(FSAVERAGE4, h)[0]), np.nan)
        sel = nodes.hemisphere.eq(h).to_numpy()
        arr[nodes.loc[sel, 'ico_node_id'].to_numpy(int)] = np.asarray(values, float)[sel]
        out[h] = arr
    return out


# ---- Export + provenance ----
PANELS = {}

def _commit(path):
    path = Path(path)
    try:
        rel = path.resolve().relative_to(ROOT)
    except ValueError:
        return 'external (outside repository)'
    out = subprocess.run(['git', 'log', '-1', '--format=%h', '--', str(rel)], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return out or 'untracked'


def sources_ok(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    for p in missing:
        display(Markdown(f'**待完成 — source not found:** `{p}`'))
    return not missing


def register(pid, stem, status, place, sources):
    PANELS[pid] = dict(panel=pid, file=stem, status=status, placement=place,
                       sources=';'.join(map(str, sources)))


def save_panel(fig, stem, data=None, sources=(), pid=None, status=None, place=None):
    """PDF + SVG (editable text) and PNG 300 dpi; plotting data CSV; sources JSON with commits."""
    for ext in ('pdf', 'svg'):
        fig.savefig(FIG / f'{stem}.{ext}')
    fig.savefig(FIG / f'{stem}.png', dpi=300)
    if data is not None:
        (data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)).to_csv(FIG / f'{stem}_data.csv', index=False)
    recs = [{'source': str(p), 'commit': _commit(p),
             'modified_utc': datetime.fromtimestamp(Path(p).stat().st_mtime, timezone.utc).isoformat() if Path(p).exists() else 'missing'}
            for p in sources]
    (FIG / f'{stem}_sources.json').write_text(json.dumps(recs, indent=2))
    if pid:
        register(pid, stem, status, place, sources)
    plt.show()
    plt.close(fig)


def pending(pid, status, place, reason, sources=()):
    register(pid, '', status, place, sources)
    display(Markdown(f'**{pid} {status}:** {reason}'))


print('Repository commit:', subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip())
print('Journal:', JOURNAL, WIDTH_MM[JOURNAL])
''')

# =============================================================== section 1
md('## 第 1 节　测量与质控')

panel('1A', 'Column construction schematic', '柱构建示意图', '原 Fig 2 示意图', '待完成', '正文', '复制 / 新画',
      'Schematic of cortical column construction (to be drawn).')
code(r'''
pending('1A', '待完成', '正文', 'No original schematic file or generator was found under analysis_results/figure2 or results/qc; needs to be drawn (vector).')
''')

panel('1B', 'Registration QC and cohort flow', '配准质控与队列流程（325 → 320 → 313 → 194）',
      '`figure2C_registration_cost_by_subject.csv`, `figure2C_registration_cost_summary.csv`; `coverage_audit.json`',
      '最终', '正文', '复制（迁移作图代码：`analysis_results/figure2/figure2_registration_qc.py::plot_registration_cost`）',
      '**a**, cohort flow. **b**, T1–DWI boundary-based registration (bbregister) minimum cost for each participant, ranked; '
      'shaded band, cohort interquartile range; dashed line, cohort median; black dashed line, robust *z* = 3.5 threshold; '
      'circled points, automatic cost outliers (labelled). Lower cost indicates better registration.')
code(r'''
# 1B — plotting code migrated from analysis_results/figure2/figure2_registration_qc.py::plot_registration_cost.
# Changes: print size, fonts/lines per spec, title removed (→ caption), cohort-flow panel added.
reg_table_p = F2METHOD / 'tables/figure2C_registration_cost_by_subject.csv'
reg_summary_p = F2METHOD / 'tables/figure2C_registration_cost_summary.csv'
cov_p = F4 / 'coverage_audit.json'
# Cohort flow: counts with a readable source are read; others are entered here and must be verified.
cov = json.loads(cov_p.read_text()) if cov_p.exists() else {}
COHORT_FLOW = [('Scanned, complete profiles', 325, 'inventory (verify: analysis_results/figure2/FULL_COHORT.md)'),
               ('Registration QC pass', cov.get('source_n', 320), 'coverage_audit.json: source_n'),
               ('Coverage ≥ 95%', cov.get('retained_n', 313), 'coverage_audit.json: retained_n'),
               ('Cognitively normal', 194, 'inventory (verify: CN cohort definition)')]
THRESHOLD = 3.5   # robust z used by the original run
if sources_ok(reg_table_p, reg_summary_p):
    table = pd.read_csv(reg_table_p, dtype={'subject_id': str}); summary = pd.read_csv(reg_summary_p)
    fig = make_figure('double', 62)
    gs = fig.add_gridspec(1, 2, width_ratios=[.55, 2])
    # a: cohort flow
    ax0 = fig.add_subplot(gs[0]); ax0.axis('off')
    for i, (lab, n, _) in enumerate(COHORT_FLOW):
        y = 1 - i * .27
        ax0.text(.5, y, f'{lab}\n$n$ = {n}', ha='center', va='center', fontsize=6,
                 bbox=dict(boxstyle='round,pad=0.35', fc='white', ec=INK, lw=.5), transform=ax0.transAxes)
        if i:
            ax0.annotate('', xy=(.5, y + .085), xytext=(.5, y + .185), xycoords='axes fraction',
                         arrowprops=dict(arrowstyle='-|>', lw=.5, color=INK, mutation_scale=5))
    ax0.set_ylim(0, 1)
    # b: registration cost (original drawing code)
    ax = fig.add_subplot(gs[1])
    valid = table.loc[table['mincost_valid']].sort_values('bbregister_mincost').copy()
    valid['rank'] = np.arange(1, len(valid) + 1)
    stats = summary.iloc[0]
    styles = {'included/pass': (PALETTE['blue'], 'o', 'Included'), 'review': (PALETTE['orange'], 'o', 'Reviewed'),
              'not reviewed': ('#8C8C8C', 'o', 'Not reviewed'), 'excluded/fail': (PALETTE['orange'], 'x', 'Excluded')}
    for status, (color, marker, lab) in styles.items():
        part = valid.loc[valid['plot_status'].eq(status)]
        if part.empty: continue
        ax.scatter(part['rank'], part['bbregister_mincost'], color=color, marker=marker, s=4, linewidth=.5, label=lab, zorder=3)
    outliers = valid.loc[valid['automatic_cost_outlier']]
    ax.scatter(outliers['rank'], outliers['bbregister_mincost'], facecolors='none', edgecolors='black', s=14, linewidth=.5,
               label='Automatic cost outlier', zorder=4)
    labels = valid.loc[valid['automatic_cost_outlier'] | valid['plot_status'].eq('excluded/fail')].sort_values('bbregister_mincost')
    label_y = labels['bbregister_mincost'].to_numpy(copy=True)
    for k in range(1, len(label_y)):
        label_y[k] = max(label_y[k], label_y[k - 1] + 0.016)
    label_x = len(valid) + 8
    for row, y_position in zip(labels.itertuples(index=False), label_y):
        ax.annotate(row.subject_id, (row.rank, row.bbregister_mincost), xytext=(label_x, y_position), textcoords='data',
                    arrowprops={'arrowstyle': '-', 'color': '#666666', 'linewidth': 0.3}, va='center', fontsize=5)
    median, q25, q75 = stats['median_cost'], stats['q25_cost'], stats['q75_cost']
    mad = np.median(np.abs(valid['bbregister_mincost'] - median))
    robust_cost_threshold = median + THRESHOLD * mad / 0.6745
    ax.axhspan(q25, q75, color=PALETTE['blue'], alpha=0.10, lw=0, label='Cohort IQR')
    ax.axhline(median, color=PALETTE['blue'], linestyle='--', linewidth=.5)
    ax.axhline(robust_cost_threshold, color='black', linestyle='--', linewidth=.5, label=f'Robust $z$ = {THRESHOLD:g}')
    ax.set(xlabel='Participants ranked by registration cost', ylabel='bbregister minimum cost', xlim=(0, len(valid) + 38))
    ax.legend(ncol=2, loc='upper left', borderaxespad=.2)
    panel_labels(fig, [ax0, ax])
    flow = pd.DataFrame(COHORT_FLOW, columns=['step', 'n', 'source'])
    save_panel(fig, 'S1B_Fig2C_registration_qc', valid[['subject_id', 'rank', 'bbregister_mincost', 'plot_status', 'automatic_cost_outlier']],
               [reg_table_p, reg_summary_p, cov_p], '1B', '最终', '正文')
    display(flow)
''')

panel('1C', 'Method agreement summary', '两种比较的剖面 *r* 和标准化 MAE（小提琴图）',
      '`figure2_full_cohort_fsaverage/common_cohort/subject_metrics.csv`（原 Fig 2A–B 汇总表）',
      '最终', '正文', '重画（迁移 `analysis_results/figure2/plot_full_cohort.py::violin_box`）',
      'Subject-level agreement between sampling methods in the common cohort. **a**, subject median profile correlation (*r*); '
      '**b**, subject median symmetric normalized mean absolute error (sNMAE, %). Violins show individual participants; '
      'box, interquartile range; line, median. O2-Column and O2-FS are compared with O3 (definitions in Methods). *n* per comparison in the panel.')
code(r'''
# 1C — redrawn from the original subject summary; violin helper = qc.publication_style.subject_violin (as in plot_full_cohort.py).
metrics_p = F2FULL / 'common_cohort/subject_metrics.csv'
NAMES = {'O2Column_vs_O3': 'O2-Column\nvs O3', 'O2FS_vs_O3': 'O2-FS\nvs O3'}
METRICS = [('profile_r', 'Profile correlation, $r$'), ('profile_snmae_pct', 'sNMAE (%)')]
if sources_ok(metrics_p):
    data = pd.read_csv(metrics_p)
    fig, axes = subplots('single', 55, 1, 2)
    rows = []
    for ax, (metric, ylabel) in zip(axes, METRICS):
        for pos, (slug, name) in enumerate(NAMES.items()):
            v = data.loc[data.comparison.eq(slug) & data.metric.eq(metric), 'subject_median'].dropna().to_numpy()
            subject_violin(ax, v, position=pos, color=COMPARISON_COLORS[slug], single_group=False, showfliers=False, width=.6)
            rows += [{'comparison': slug, 'metric': metric, 'subject_median': x} for x in v]
            if metric == 'profile_r':
                ax.text(pos, 1.0, f'$n$ = {len(v)}', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5.5)
        ax.set(xticks=range(len(NAMES)), xticklabels=list(NAMES.values()), ylabel=ylabel, xlim=(-.6, len(NAMES) - .4))
        thin_lines(ax)
    panel_labels(fig, axes)
    save_panel(fig, 'S1C_Fig2AB_method_agreement', pd.DataFrame(rows), [metrics_p], '1C', '最终', '正文')
''')

panel('1S-1', 'Vertex-level agreement maps', '顶点水平的一致性地图', '`common_cohort/{comparison}_agreement_map_{lh,rh}.csv`',
      '最终', '补充', '复制（迁移 `plot_full_cohort.py::plot_surface`）',
      'Vertex-wise Fisher-averaged profile correlation between methods on the fsaverage inflated surface '
      '(left lateral, left medial, right lateral, right medial). Vertices valid in < 80% of participants and the medial wall are gray. '
      '**Colour ranges differ between rows** (O2-Column vs O3: 0.98–1.00; O2-FS vs O3: 0.80–1.00) to show detail; values below the range are saturated.')
code(r'''
# 1S-1 — migrated from analysis_results/figure2/plot_full_cohort.py::plot_surface (ranges, masking rule unchanged).
SURFACE_RANGES = {'O2Column_vs_O3': (.98, 1.), 'O2FS_vs_O3': (.8, 1.)}
ROW_LABEL = {'O2Column_vs_O3': 'O2-Column vs O3', 'O2FS_vs_O3': 'O2-FS vs O3'}
SURFACE_CMAP = plt.colormaps['RdBu_r']
paths = [F2FULL / f'common_cohort/{s}_agreement_map_{h}.csv' for s in SURFACE_RANGES for h in ('lh', 'rh')]
if sources_ok(*paths):
    fig = make_figure('double', 70, layout=None)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, .05], wspace=0, hspace=.05, left=.04, right=.93)
    out = []
    for r, (slug, (vmin, vmax)) in enumerate(SURFACE_RANGES.items()):
        maps = {}
        for h in ('lh', 'rh'):
            t = pd.read_csv(F2FULL / f'common_cohort/{slug}_agreement_map_{h}.csv')
            v = t.mean_profile_r_fisher.to_numpy(float, copy=True)
            v[t.valid_subject_fraction.to_numpy() < .8] = np.nan
            maps[h] = v
            out.append(pd.DataFrame({'comparison': slug, 'hemi': h, 'vertex': np.arange(len(v)), 'value': v}))
        axs = brain_row(fig, [gs[r, j] for j in range(4)], maps, vmin, vmax, SURFACE_CMAP)
        axs[0].text2D(-.05, .5, ROW_LABEL[slug], transform=axs[0].transAxes, rotation=90, ha='center', va='center', fontsize=6)
        brain_colorbar(fig, fig.add_subplot(gs[r, 4]), vmin, vmax, SURFACE_CMAP, 'Profile $r$ (Fisher mean)')
    for j, (h, view) in enumerate(VIEWS):
        fig.text(.04 + (j + .5) * (.89 / 4.05), .97, f'{"Left" if h == "lh" else "Right"} {view}', ha='center', fontsize=6)
    save_panel(fig, 'S1S1_Fig2A_vertex_agreement', pd.concat(out), paths, '1S-1', '最终', '补充')
''')

panel('1S-2', 'Method difference vs curvature', '方法差异与曲率的关系', '`common_cohort/curvature_summary.csv`',
      '最终', '补充', '复制（迁移 `plot_full_cohort.py` 曲率面板）',
      'Subject median profile MAE between methods as a function of subject-specific curvature bin. Line, median across participants; '
      'band, interquartile range across participants. Both comparisons share the axes.')
code(r'''
# 1S-2 — migrated from analysis_results/figure2/plot_full_cohort.py (curvature panel); both comparisons on shared axes.
curve_p = F2FULL / 'common_cohort/curvature_summary.csv'
if sources_ok(curve_p):
    curve = pd.read_csv(curve_p)
    fig, (ax,) = subplots('single', 55)
    for slug, lab in [('O2Column_vs_O3', 'O2-Column vs O3'), ('O2FS_vs_O3', 'O2-FS vs O3')]:
        c = curve.loc[curve.comparison.eq(slug)].sort_values('curvature_bin')
        ls, mk = '-', 'o'
        ax.plot(c.median_curvature_across_subjects, c.median_mae_across_subjects, ls=ls, marker=mk, ms=MS,
                color=COMPARISON_COLORS[slug], label=lab)
        ax.fill_between(c.median_curvature_across_subjects, c.q25_mae_across_subjects, c.q75_mae_across_subjects,
                        color=COMPARISON_COLORS[slug], alpha=.12, lw=0)
    ax.set(xlabel='Curvature bin (subject median, 1/mm)', ylabel='Profile MAE (µm²/ms)')
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v * 1e3:.2f}'))
    ax.legend(loc='upper left')
    save_panel(fig, 'S1S2_Fig2B_curvature', curve, [curve_p], '1S-2', '最终', '补充')
''')

panel('1S-3', 'Readout-time spot check', '读出时间抽查：每层的比值和 *r*', '`validation_pre_nm/task2/all_subject_depth_metrics.csv`',
      '初步', '补充', '新增',
      'Effect of correcting the readout time in five participants. **a**, median absolute MD change divided by the CN reference SD at each depth; '
      '**b**, node-wise Pearson *r* between old and new MD at each depth. One line per participant (*n* = 5).')
code(r'''
# 1S-3 — new panel from the saved per-depth audit table (no recomputation).
rt_p = AR / 'validation_pre_nm/task2/all_subject_depth_metrics.csv'
if sources_ok(rt_p):
    rt = pd.read_csv(rt_p)
    fig, axes = subplots('medium', 52, 1, 2)
    colors = [PALETTE[k] for k in ('blue', 'orange', 'red', 'light_blue', 'gray')]
    for (sid, g), c in zip(rt.groupby('subject_id'), colors):
        axes[0].plot(g.depth_fraction, g.median_absolute_difference_over_SD, color=c, label=sid)
        axes[1].plot(g.depth_fraction, g.nodewise_pearson_r, color=c)
    axes[0].set(xlabel=DEPTH_LABEL, ylabel='Median |ΔMD| / reference SD')
    axes[1].set(xlabel=DEPTH_LABEL, ylabel='Node-wise $r$ (old vs new)')
    axes[0].legend(fontsize=5, loc='upper left')
    panel_labels(fig, axes)
    save_panel(fig, 'S1S3_NEW_readout_time', rt, [rt_p], '1S-3', '初步', '补充')
''')

panel('1S-4', 'Geometry and age', '厚度、curv、sulc 的节点年龄效应分布', '`curvature_age_check/outputs/node_age_regression.csv`',
      '最终', '补充', '新增',
      'Node-level age effects on cortical geometry in CN participants (*n* = 193–194 per node). Age slope per decade divided by the node SD, '
      'for thickness, curvature, absolute curvature and sulcal depth; violins show all ico4 nodes.')
code(r'''
# 1S-4 — distribution of saved node-level slopes (no refit).
geo_p = AR / 'curvature_age_check/outputs/node_age_regression.csv'
GEO = {'thickness': 'Thickness', 'curv': 'Curvature', 'abs_curv': '|Curvature|', 'sulc': 'Sulcal depth'}
if sources_ok(geo_p):
    q = pd.read_csv(geo_p)
    fig, (ax,) = subplots('single', 50)
    for pos, (m, lab) in enumerate(GEO.items()):
        v = q.loc[q.measure.eq(m), 'slope_decade_over_sd'].dropna().to_numpy()
        subject_violin(ax, v, position=pos, color=PALETTE['blue'], single_group=False, showfliers=False, width=.6)
    thin_lines(ax)
    ref_line(ax)
    ax.set(xticks=range(len(GEO)), xticklabels=list(GEO.values()), xlim=(-.6, len(GEO) - .4),
           ylabel='Age slope per decade / node SD')
    save_panel(fig, 'S1S4_NEW_geometry_age', q[['measure', 'node', 'hemisphere', 'slope_decade_over_sd']], [geo_p], '1S-4', '最终', '补充')
''')

# =============================================================== section 2
md('## 第 2 节　信息量：空间线')

panel('2A', 'Distance-dependent profile similarity vs null', '剖面相似性随距离变化：真实数据 vs 零模型',
      '`acquisition_null_fwhm0_seedfix/cohort/figure4B_acquisition_group_summary.csv`',
      '初步', '正文', '复制（迁移 `figure4/scripts/plot_ico5_formal_b.py::draw_real_and_null / draw_residual`）；匹配 FWHM 版本出来后改为重画',
      '**a**, profile-shape dissimilarity (1 − *r*) between column pairs as a function of white-surface geodesic distance for real data and '
      'the acquisition/sampling null (FWHM = 0 mm). Lines, median across participants; bands, interquartile range. **b**, residual local-excess '
      'similarity (real − null). *n* = 313.')
code(r'''
# 2A — migrated from figure4/scripts/plot_ico5_formal_b.py (draw_real_and_null, draw_residual). Size/lines per spec.
group_p = F4 / 'acquisition_null_fwhm0_seedfix/cohort/figure4B_acquisition_group_summary.csv'
if sources_ok(group_p):
    group = pd.read_csv(group_p)
    table = group.loc[group.n_realizations.eq(int(group.n_realizations.max()))].sort_values('distance_bin_index')
    x = table.distance_bin_index.to_numpy(dtype=float) * 2 + 1
    fig, axes = subplots('double', 55, 1, 2)
    ax = axes[0]
    ax.plot(x, table.real_dissimilarity_median, color=PALETTE['red'], ls='-', marker='o', markevery=2, label='Real')
    ax.fill_between(x, table.real_dissimilarity_q25, table.real_dissimilarity_q75, color=PALETTE['red'], alpha=.12, lw=0)
    ax.plot(x, table.null_dissimilarity_median, color=PALETTE['blue'], ls='-', marker='o', markevery=2, label='Null model')
    ax.fill_between(x, table.null_dissimilarity_q25, table.null_dissimilarity_q75, color=PALETTE['blue'], alpha=.12, lw=0)
    ax.set(xlabel='Geodesic distance (mm)', ylabel='Profile dissimilarity (1 − $r$)'); ax.legend(loc='lower right')
    ax = axes[1]
    ax.plot(x, table.real_minus_null_local_excess_median, color=PALETTE['orange'], marker='o', ms=MS)
    ax.fill_between(x, table.real_minus_null_local_excess_q25, table.real_minus_null_local_excess_q75, color=PALETTE['orange'], alpha=.16, lw=0)
    ref_line(ax)
    ax.set(xlabel='Geodesic distance (mm)', ylabel='Residual local-excess similarity\n(real − null)')
    panel_labels(fig, axes)
    save_panel(fig, 'S2A_Fig4B_real_vs_null', table, [group_p], '2A', '初步', '正文')
''')

panel('2B', 'Matched-smoothness null', 'FWHM 敏感性曲线与临界点', '`results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15/acquisition_null_matched_fwhm/cohort/`',
      '待完成', '正文', '新增', 'Null model with smoothness matched to the measured effective FWHM (2.12 mm).')
code(r'''
if sources_ok(F4_MATCHED):
    display(sorted(p.name for p in F4_MATCHED.iterdir()))
pending('2B', '待完成', '正文', 'Matched-FWHM null outputs not found yet; replace 2A real-vs-null with the matched version when available.', [F4_MATCHED])
''')

panel('2C', 'Correlation length', '相关长度 λ 与分半信度', '`correlation_length/cohort/figure4C_correlation_length_fits.csv`',
      '最终（解释待定）', '正文', '复制（迁移 `figure4/scripts/summarize_ico5_formal_c.py::plot_cached`）',
      '**a**, distribution of the fitted correlation length λ across participants (full-data fits; acceptable fits only). '
      '**b**, split-half reliability: λ from fixed half 1 vs half 2; dashed line, identity. *n* = 313.')
code(r'''
# 2C — migrated from figure4/scripts/summarize_ico5_formal_c.py::plot_cached.
fits_p = F4 / 'correlation_length/cohort/figure4C_correlation_length_fits.csv'
if sources_ok(fits_p):
    fits = pd.read_csv(fits_p)
    full = fits.loc[fits.fit_scope.eq('full') & fits.fit_acceptable].copy()
    paired = fits.loc[fits.fit_scope.isin(['fixed_half_1', 'fixed_half_2']) & fits.fit_acceptable] \
        .pivot(index='subject_id', columns='fit_scope', values='lambda_mm').dropna()
    fig = make_figure('single', 55)
    gs = fig.add_gridspec(1, 2, width_ratios=[.7, 1.3])
    ax = fig.add_subplot(gs[0])
    values = full.lambda_mm.to_numpy(dtype=float); values = values[np.isfinite(values)]
    subject_violin(ax, values, position=0, color=PALETTE['blue'], single_group=False, showfliers=False, width=.6)
    thin_lines(ax)
    ax.set(xlim=(-.5, .5), xticks=[0], xticklabels=['Full data'], ylabel='Correlation length, λ (mm)')
    ax2 = fig.add_subplot(gs[1])
    ax2.scatter(paired.fixed_half_1, paired.fixed_half_2, s=3, color=PALETTE['blue'], alpha=.5, lw=0)
    low = float(min(paired.min().min(), 0)); high = float(paired.max().max()); pad = .04 * (high - low)
    ax2.plot([low, high], [low, high], **REF)
    ax2.set(xlim=(low - pad, high + pad), ylim=(low - pad, high + pad), xlabel='Half 1 λ (mm)', ylabel='Half 2 λ (mm)', aspect='equal')
    panel_labels(fig, [ax, ax2])
    save_panel(fig, 'S2C_Fig4C_correlation_length', fits, [fits_p], '2C', '最终（解释待定）', '正文')
''')

panel('2D', 'DK boundary effect', 'DK 边界效应', '`boundary_matched/formal/cohort/figure4D_group_summary.csv`',
      '最终', '正文', '复制（迁移 `figure4/scripts/summarize_boundary_matched_effect.py::plot_cached`）',
      'Distance-matched difference in profile dissimilarity between column pairs across vs within Desikan–Killiany (DK) boundaries. '
      'Line, median across participants; band, interquartile range. *n* = 313.')
code(r'''
# 2D — migrated from figure4/scripts/summarize_boundary_matched_effect.py::plot_cached.
bgroup_p = F4 / 'boundary_matched/formal/cohort/figure4D_group_summary.csv'
if sources_ok(bgroup_p):
    group = pd.read_csv(bgroup_p)
    x = group['distance_bin_index'].to_numpy(float) * 2 + 1
    fig, (ax,) = subplots('single', 50)
    ref_line(ax)
    ax.plot(x, group['delta_d_median'], color=PALETTE['blue'], marker='o', ms=MS)
    ax.fill_between(x, group['delta_d_q25'], group['delta_d_q75'], color=PALETTE['blue'], alpha=.12, lw=0)
    ax.set(xlabel='Geodesic distance (mm)', ylabel='Δ profile dissimilarity\n(across − within boundary)',
           xlim=(0, 10), xticks=np.arange(0, 11, 2))
    save_panel(fig, 'S2D_Fig4D_dk_boundary', group, [bgroup_p], '2D', '最终', '正文')
''')

panel('2E', 'Point-sampling density sequence', '点采样密度序列（ico3/4/5/完整 fsaverage）',
      '`validation_pre_nm/task3/summary/spatial/representation_metrics.csv`, `original_Holm32_comparisons.csv` (R6, N = 193)',
      '初步', '正文', '重画（迁移原 Fig 5 `plot_figure5.ipynb` 分组面板样式）',
      'Age-prediction performance (ΔR² over covariates, log MD) by point-sampling density; **a**, primary; **b**, thickness adjusted. '
      'Points, estimates; bars, 95% CI (participant bootstrap). Paired differences vs ico4 are given in the data table. Both panels share the *y* axis.')
code(r'''
# 2E — Figure 5 grouped-panel layout (plot_figure5.ipynb) with spec marker/line sizes; values read directly.
# R6 (N = 193) spatial-scale run; the earlier spatial_scale_unified CN196 run is superseded
# (D0343 sex mis-coded; see depth_gap_check/README.md). Columns renamed to the old schema.
m_p = AR / 'validation_pre_nm/task3/summary/spatial/representation_metrics.csv'
pr_p = AR / 'validation_pre_nm/task3/summary/spatial/original_Holm32_comparisons.csv'
def read_r6_spatial(path):
    d = pd.read_csv(path).rename(columns={'transform': 'md_transform', 'representation': 'scale', 'ci95_low': 'ci_low', 'ci95_high': 'ci_high'})
    if 'test' in d: d['test'] = d['test'].replace({'equivalence': 'equivalence_margin_0.01'})
    return d.rename(columns={'ci_low': 'delta_r2_ci_low', 'ci_high': 'delta_r2_ci_high'}) if 'delta_r2' in d else d
ANALYSES = [('primary', 'Primary'), ('thickness_adjusted', 'Thickness adjusted')]
ORDER = ['ico3', 'ico4', 'ico5', 'fsaverage']; LAB = ['ico3', 'ico4', 'ico5', 'Full\nfsaverage']
COLS = [PALETTE['light_blue'], PALETTE['red'], PALETTE['orange'], PALETTE['blue']]
if sources_ok(m_p, pr_p):
    m = read_r6_spatial(m_p); pr = read_r6_spatial(pr_p)
    fig, axes = subplots('single', 55, 1, 2, sharey=True)
    rows = []
    for ax, (a, title) in zip(axes, ANALYSES):
        r = m[(m.analysis == a) & (m.md_transform == 'log')].set_index('scale').loc[ORDER]
        for i, (s, c) in enumerate(zip(ORDER, COLS)):
            point_ci(ax, i, r.loc[s].delta_r2, r.loc[s].delta_r2_ci_low, r.loc[s].delta_r2_ci_high, color=c)
        ax.set(xticks=range(len(ORDER)), xticklabels=LAB, xlim=(-.5, len(ORDER) - .5))
        ax.text(.5, 1.0, title, transform=ax.transAxes, ha='center', va='bottom', fontsize=6)
        rows.append(r.reset_index().assign(analysis=a))
    axes[0].set_ylabel('ΔR² over covariates')
    panel_labels(fig, axes)
    paired = pr[(pr.md_transform == 'log') & (pr.test == 'two_sided_difference')]
    save_panel(fig, 'S2E_Fig5_sampling_density', pd.concat(rows), [m_p, pr_p], '2E', '初步', '正文')
    display(paired[['analysis', 'scale', 'reference', 'delta_r2_difference', 'ci_low', 'ci_high', 'p_raw', 'p_holm_32']].round(4))
''')

panel('2F', 'Column vs region', '柱 vs 区域：DK 区域均值、DK 区域 profile、ico4 柱均值、完整柱（R6，N = 193）',
      '`validation_pre_nm/task3/summary/representations/representation_metrics.csv`, `original_Holm38_comparisons.csv`',
      '初步', '正文', '新增（同 2E 样式）',
      'Age-prediction performance (ΔR² over covariates, log MD) of regional (DK) and column (ico4) representations; **a**, primary; **b**, thickness adjusted '
      '(shared *y* axis). Points, estimates; bars, 95% CI (participant bootstrap, 10,000 resamples). *n* = 193. Paired differences with Holm-adjusted *p* '
      '(38-test family) in the data table.')
code(r'''
# 2F — region vs column representations, R6 (N = 193).
R6S = AR / 'validation_pre_nm/task3/summary'
rep_p = R6S / 'representations/representation_metrics.csv'
pair_p = R6S / 'representations/original_Holm38_comparisons.csv'
def read_rep(p):
    d = pd.read_csv(p)
    return d[d['transform'] == 'log'].rename(columns={'ci95_low': 'delta_r2_ci_low', 'ci95_high': 'delta_r2_ci_high'})
def read_pair(p):
    return pd.read_csv(p).rename(columns={'ci95_low': 'ci_low', 'ci95_high': 'ci_high'})
# Column-level paired comparisons (full − mean, 6 depths − full, PCA-3 − full), descriptive two-sided centered p
# (same p as the depth figure) and non-inferiority p (margin −0.01); computed by compute_column_paired_r6.py.
colpair_p = HERE / 'derived/S3D_column_paired_R6.csv'
def read_colpair(p):
    return pd.read_csv(p)
REGCOL = [('R-reg-mean', 'DK region\nmean'), ('R-reg-prof', 'DK region\nprofile'), ('R-col-mean', 'Column\nmean'), ('R-col-full', 'Full\ncolumn')]
REGCOL_COLORS = [PALETTE['gray'], PALETTE['gray'], PALETTE['light_blue'], PALETTE['blue']]
if sources_ok(rep_p, pair_p):
    m = read_rep(rep_p)
    fig, axes = subplots('single', 55, 1, 2, sharey=True)
    rows = []
    for ax, (a, title) in zip(axes, ANALYSES):
        r = m[m.analysis.eq(a)].set_index('representation')
        for i, ((k, _), c) in enumerate(zip(REGCOL, REGCOL_COLORS)):
            q = r.loc[k]
            point_ci(ax, i, q.delta_r2, q.delta_r2_ci_low, q.delta_r2_ci_high, color=c)
            rows.append(dict(analysis=a, representation=k, delta_r2=q.delta_r2, ci_low=q.delta_r2_ci_low, ci_high=q.delta_r2_ci_high))
        ax.set(xticks=range(len(REGCOL)), xticklabels=[l for _, l in REGCOL], xlim=(-.5, len(REGCOL) - .5))
        ax.text(.5, 1.0, title, transform=ax.transAxes, ha='center', va='bottom', fontsize=6)
    axes[0].set_ylabel('ΔR² over covariates')
    panel_labels(fig, axes)
    save_panel(fig, 'S2F_NEW_column_vs_region', pd.DataFrame(rows), [rep_p, pair_p], '2F', '初步', '正文')
    pr6 = read_pair(pair_p)
    keep = [('R-col-mean', 'R-reg-mean'), ('R-reg-prof', 'R-reg-mean'), ('R-col-mean', 'R-reg-prof'), ('R-col-full', 'R-reg-mean'), ('R-col-full', 'R-reg-prof')]
    # 2 × 2 (region/column × mean/profile) ΔR², both analyses, read directly from representation_metrics.
    t22 = m[m.representation.isin(['R-reg-mean', 'R-reg-prof', 'R-col-mean', 'R-col-full'])].assign(
        level=lambda x: np.where(x.representation.str.startswith('R-reg'), 'region (DK)', 'column (ico4)'),
        summary=lambda x: np.where(x.representation.isin(['R-reg-mean', 'R-col-mean']), 'mean', 'profile'))
    display(t22.pivot_table(index=['analysis', 'level'], columns='summary', values='delta_r2').round(3))
    display(pr6[[(a, b) in keep for a, b in zip(pr6.representation, pr6.reference)]][
        ['analysis', 'representation', 'reference', 'delta_r2_difference', 'ci_low', 'ci_high', 'p_raw', 'p_holm_38']].round(4))
''')

panel('2S-1', 'Effective smoothness', '有效平滑度估计（2 种噪声图 × 2 种掩膜）', '`figure4/audits/psf_basis/afni_fwhm_by_subject.csv`, `matched_fwhm.json`',
      '最终', '补充', '新增',
      'Effective smoothness (AFNI 3dFWHMx ACF effective FWHM) of DWI noise maps in 30 participants, for two noise maps '
      '(b0 difference, tensor residual) within two masks (brain; rasterized O3 cortical ribbon). Points, participants; black bar, median. '
      'Dashed line, matched FWHM used for the null model (tensor residual, cortical ribbon).')
code(r'''
# 2S-1 — participant values from the saved AFNI audit.
fw_p = AR / 'figure4/audits/psf_basis/afni_fwhm_by_subject.csv'; mf_p = AR / 'figure4/audits/psf_basis/matched_fwhm.json'
COMBOS = [('b0_difference', 'brain'), ('b0_difference', 'gray_matter_o3_rasterized'),
          ('tensor_residual', 'brain'), ('tensor_residual', 'gray_matter_o3_rasterized')]
LAB = ['b0 diff.\nbrain', 'b0 diff.\nribbon', 'Tensor res.\nbrain', 'Tensor res.\nribbon']
if sources_ok(fw_p, mf_p):
    fw = pd.read_csv(fw_p); matched = json.loads(mf_p.read_text())['matched_fwhm_mm']
    fig, (ax,) = subplots('single', 50)
    rng = np.random.default_rng(0)
    for i, (nm, mk) in enumerate(COMBOS):
        v = fw.loc[fw.noise_map.eq(nm) & fw['mask'].eq(mk), 'acf_effective_fwhm_mm'].to_numpy()
        ribbon = mk != 'brain'
        ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=4, lw=.4,
                   facecolors=PALETTE['blue'] if ribbon else 'white', edgecolors=PALETTE['blue'], zorder=2)
        ax.hlines(np.median(v), i - .25, i + .25, color='black', lw=.75, zorder=3)
    ref_line(ax, matched)
    ax.set(xticks=range(4), xticklabels=LAB, xlim=(-.6, 3.6), ylabel='Effective FWHM (mm)')
    save_panel(fig, 'S2S1_NEW_effective_fwhm', fw, [fw_p, mf_p], '2S-1', '最终', '补充')
''')

panel('2S-2', 'Alternative spatial representations', 'Schaefer 区域 profile、ico4 patch 平均',
      '`summary_notebook/derived/S2S2_patch_paired_R6.csv` (from R6 subject losses, `compute_patch_paired_r6.py`); `validation_pre_nm/task3/summary/spatial/original_Holm32_comparisons.csv` (N = 193)',
      '最终', '补充', '新增',
      'Paired ΔR² differences for alternative spatial representations (exploratory, uncorrected). Open circles, estimates; bars, 95% CI '
      '(participant bootstrap), *n* = 193. Patch = full depth profile of ico4 patch means.')
code(r'''
# 2S-2 — paired differences read from saved outputs; exploratory → open markers.
pc_p = AR / 'summary_notebook/derived/S2S2_patch_paired_R6.csv'
if sources_ok(pc_p, pr_p):
    pc = pd.read_csv(pc_p)
    sch = read_r6_spatial(pr_p)
    sch = sch[(sch.md_transform == 'log') & (sch.test == 'two_sided_difference') & sch.scale.str.startswith('Schaefer')]
    rows = [dict(analysis=r.analysis, label=f'{r.patch.replace("_", " ")} − {r.reference}', est=r.delta_r2_difference, lo=r.ci_low, hi=r.ci_high)
            for r in pc.itertuples()]
    rows += [dict(analysis=r.analysis, label=f'{r.scale} − ico4', est=r.delta_r2_difference, lo=r.ci_low, hi=r.ci_high) for r in sch.itertuples()]
    d = pd.DataFrame(rows)
    labels = list(dict.fromkeys(d.label))
    fig, (ax,) = subplots('medium', 10 + 4.2 * len(labels))
    for k, (a, c, off) in enumerate([('primary', PALETTE['blue'], -.15), ('thickness_adjusted', PALETTE['orange'], .15)]):
        g = d[d.analysis.eq(a)]
        y = [labels.index(l) + off for l in g.label]
        point_ci(ax, g.est, y, g.lo, g.hi, color=c, horizontal=True, open_marker=True,
                 label='Primary' if a == 'primary' else 'Thickness adjusted')
    ref_line(ax, 0, 'v')
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel='Paired ΔR² difference'); ax.invert_yaxis()
    ax.legend(loc='lower right')
    save_panel(fig, 'S2S2_NEW_alt_spatial_representations', d, [pc_p, pr_p], '2S-2', '最终', '补充')
''')

# =============================================================== section 3
md('## 第 3 节　信息量：深度线（原 Fig 3 整体重画）')

panel('3A', 'Thickness-tertile profiles, before/after adjustment', '按厚度三分位，调整前后的平均剖面',
      '原 Fig 3A 数据 + 任务 4 的局部厚度调整', '待完成', '正文', '重画',
      'Mean MD–depth profiles by thickness tertile before and after local thickness adjustment.')
code(r'''
pending('3A', '待完成', '正文', 'Task 4 local-thickness-adjusted tertile profiles are not saved yet. '
        '3S-1 below shows the original Fig 3 regional profiles (raw vs original regional adjustment) as the provisional reference.')
''')

panel('3B', 'PCA-N loadings and variance', 'PC1–PC3 载荷（PCA-N 年轻组基）与方差解释',
      '`figure6_modeling/outputs/pca_n/basis_loadings.csv`, `variance_explained.csv`', '初步', '正文',
      '重画（原 Fig 3B 只有 PC1、PC2）',
      '**a**, loadings of the young-reference PCA basis (PCA-N, *n* = 37 young CN) across relative cortical depth. '
      '**b**, fraction of profile variance explained by each component (first five shown). '
      'PC2 orientation: positive = higher MD in outer than inner cortex (sign of the stored PC2 loading reversed for display).')
code(r'''
# 3B — PCA-N basis (stored loadings). PC2 is multiplied by −1 so that positive = higher MD in outer than inner cortex
# (the stored PC2 loading is negative at the pial side). PC1 and PC3 as stored.
b_p, v_p = PN / 'basis_loadings.csv', PN / 'variance_explained.csv'
PC_SIGN = {'PC1': 1, 'PC2': -1, 'PC3': 1}
if sources_ok(b_p, v_p):
    b = pd.read_csv(b_p); v = pd.read_csv(v_p)
    depth = b.depth_index / b.depth_index.max()
    assert b.PC2.iloc[0] * PC_SIGN['PC2'] > b.PC2.iloc[-1] * PC_SIGN['PC2'], 'check PC2 orientation'
    fig = make_figure('double', 55)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1])
    ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
    draw_loadings(ax, b, v, PC_SIGN)
    shown = v[v.component.le(5)]
    colors = [PC_STYLE.get(f'PC{c}', {}).get('color', '#B8B8B8') for c in shown.component]
    ax2.bar(shown.component, 100 * shown.variance_fraction, color=colors, width=.65, lw=0)
    for c, f in zip(shown.component, shown.variance_fraction):
        ax2.text(c, 100 * f, f'{100 * f:.1f}', ha='center', va='bottom', fontsize=5.5)
    ax2.set(xticks=shown.component, xticklabels=[f'PC{c}' for c in shown.component], ylabel='Variance explained (%)')
    panel_labels(fig, [ax, ax2])
    save_panel(fig, 'S3B_NEW_pcan_loadings_variance', b.assign(PC2_display=PC_SIGN['PC2'] * b.PC2), [b_p, v_p], '3B', '初步', '正文')
''')

panel('3C', 'PC score maps', 'PC1–PC3 score map（组平均剖面投影到 PCA-N 载荷），年轻组与老年组',
      '`figure6_modeling/pca_n_notebook/figures/data/FigS3_PCAN_scores_{young,older}_CN.csv`（PCA-N notebook 输出）', '初步', '正文',
      '新增（读取 PCA-N notebook 保存的数据；画法同 5C）',
      'Group-mean MD profiles projected onto the PCA-N loadings (PC1–PC3), centred on the cortical mean of each group, on the fsaverage4 inflated surface '
      '(ico4 nodes). **a**, young CN (*n* = 37); **b**, older CN (*n* = 156). Zero = group cortical mean. Colour limits are symmetric around 0, set per PC '
      'from the pooled young and older values (larger of the |2nd| and |98th| percentiles) and shared between **a** and **b**; values beyond the limits are saturated; '
      'medial wall gray. Units: log MD. PC2: positive = higher MD in outer than inner cortex.')
code(r'''
# 3C — data saved by the PCA-N notebook (cell computing scores_by_group / centered_scores); limits as in that notebook.
SC = AR / 'figure6_modeling/pca_n_notebook/figures/data'
sy_p, so_p, pos_p = SC / 'FigS3_PCAN_scores_young_CN.csv', SC / 'FigS3_PCAN_scores_older_CN.csv', F6 / 'task6_r7/t_layer/positions.csv'
GROUPS3C = [('young_CN', sy_p, 37), ('older_CN', so_p, 156)]
if sources_ok(sy_p, so_p, pos_p):
    metadata = pd.read_csv(pos_p).query('depth_index == 0').sort_values('node_position').reset_index(drop=True)
    data = {g: pd.read_csv(path) for g, path, _ in GROUPS3C}
    for d in data.values():
        assert (d.node_position.to_numpy() == metadata.node_position.to_numpy()).all()
    pooled = {pc: np.r_[data['young_CN'][pc], data['older_CN'][pc]] for pc in PC_STYLE}
    vmaxes = {pc: max(abs(np.nanquantile(v, .02)), abs(np.nanquantile(v, .98))) for pc, v in pooled.items()}
    print('Shared limits:', {k: round(v, 3) for k, v in vmaxes.items()})
    for (g, path, n), letter in zip(GROUPS3C, 'ab'):
        fig = pcan_surface_rows([(pc, data[g][pc].to_numpy()) for pc in PC_STYLE], metadata, vmaxes, 'Score (log MD)')
        fig.text(.005, .97, letter if JOURNAL == 'nature' else letter.upper(), fontsize=8, fontweight='bold', va='top')
        save_panel(fig, f'S3C_NEW_pcan_score_map_{g}', data[g], [path, pos_p], f'3C-{letter}', '初步', '正文')
''')

panel('3D', 'Adding depth at the column level', 'ico4 柱均值 vs 21 / 6 深度 vs PCA-3：主分析与调整厚度',
      '`validation_pre_nm/task3/summary/representations/representation_metrics.csv`; 配对差值 `original_Holm38_comparisons.csv`、'
      '`derived/S3D_column_paired_R6.csv`（`compute_column_paired_r6.py`，R6，N = 193）；6 深度 `depth_series/depth_series_results.csv`（R6 设定）', '初步', '正文', '重画（原 Fig 5C 分组样式，同 2E）',
      'Age-prediction performance (ΔR² over covariates) of ico4 column representations: column mean MD; the column profile sampled at 21 depths and at 6 depths (0, 4, …, 20); and the 21-depth profile reduced to three principal components (PCA-3); **a**, primary; **b**, thickness adjusted (shared *y* axis). Points, estimates; bars, 95% CI (participant bootstrap, 10,000 resamples). *n* = 193 (R6). Brackets, two-sided centered bootstrap *p* of the paired difference (\\*\\* *p* < .01, \\*\\*\\* *p* < .001, ns *p* ≥ .05): 21 depths − column mean (descriptive; not in the 38-test family); PCA-3 − 21 depths, ns in both analyses. PCA-3 − 21 depths also passed the preregistered non-inferiority test (margin −0.01, Holm, 38-test family); "ns" refers only to the two-sided difference. 6 depths − 21 depths is descriptive and given in the data table.')
code(r'''
# 3D — marginal ΔR² for column mean, 21 depths, 6 depths and PCA-3 (same layout as 2E); paired p read from saved outputs.
# R6 (N = 193) sources and readers defined in 2F (rep_p, pair_p, colpair_p, read_rep, read_pair, read_colpair).
COLUMN_REPS = [('R-col-mean', 'Column\nmean'), ('R-col-full', '21'), ('R-col-pts-6', '6'), ('R-col-pca-3', 'PCA-3')]
COL_COLORS = [PALETTE['light_blue'], PALETTE['blue'], PALETTE['gray'], PALETTE['orange']]
# Brackets (two-sided centered bootstrap p, compute_column_paired_r6.py): 21 depths − column mean; PCA-3 − 21 depths.
BRACKETS = [('R-col-full', 'R-col-mean'), ('R-col-pca-3', 'R-col-full')]
# 6 depths: 0, 4, …, 20, on the R6 cohort, folds, preprocessing and α rule; marginal ΔR² and CI from compute_column_paired_r6.py.
colmet_p = HERE / 'derived/S3D_column_metrics_R6.csv'
ANALYSES = [('primary', 'Primary'), ('thickness_adjusted', 'Thickness adjusted')]
YLIM_COLUMN = None      # shared y range, e.g. (0.1, 0.7)
def p_stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'
def bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=INK, lw=.6, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, text, ha='center', va='bottom', fontsize=6, color=INK)
if sources_ok(rep_p, colpair_p, colmet_p):
    m = pd.read_csv(colmet_p).rename(columns={'ci_low': 'delta_r2_ci_low', 'ci_high': 'delta_r2_ci_high'})
    paired_all = read_colpair(colpair_p)
    fig, axes = subplots('single', 55, 1, 2, sharey=True)
    rows = []
    idx = {rep: i for i, (rep, _) in enumerate(COLUMN_REPS)}
    for ax, (a, title) in zip(axes, ANALYSES):
        r = m[m.analysis.eq(a)].set_index('representation')
        for i, ((rep, _), c) in enumerate(zip(COLUMN_REPS, COL_COLORS)):
            q = r.loc[rep]
            point_ci(ax, i, q.delta_r2, q.delta_r2_ci_low, q.delta_r2_ci_high, color=c)
            rows.append(dict(analysis=a, representation=rep, delta_r2=q.delta_r2, ci_low=q.delta_r2_ci_low, ci_high=q.delta_r2_ci_high))
        ax.set(xticks=range(len(COLUMN_REPS)), xticklabels=[l for _, l in COLUMN_REPS], xlim=(-.5, len(COLUMN_REPS) - .5))
        ax.text(.5, 1.0, title, transform=ax.transAxes, ha='center', va='bottom', fontsize=6)
    if YLIM_COLUMN: axes[0].set_ylim(*YLIM_COLUMN)
    lo, hi = axes[0].get_ylim(); span = hi - lo
    top = m[m.representation.isin(idx)].delta_r2_ci_high.max()
    for ax, (a, _) in zip(axes, ANALYSES):
        pa = paired_all[paired_all.analysis.eq(a)].set_index(['representation', 'reference'])
        for k, (rep, ref) in enumerate(BRACKETS):
            p = pa.loc[(rep, ref), 'p_two_sided']
            bracket(ax, idx[ref], idx[rep], top + span * (.06 + .14 * k), span * .03, p_stars(p))
            rows.append(dict(analysis=a, representation=f'{rep} − {ref}', delta_r2=pa.loc[(rep, ref), 'delta_r2_difference'],
                             ci_low=pa.loc[(rep, ref), 'ci_low'], ci_high=pa.loc[(rep, ref), 'ci_high'], p_two_sided=p, label=p_stars(p)))
    axes[0].set_ylim(lo, top + span * .36)
    axes[0].set_ylabel('ΔR² over covariates')
    panel_labels(fig, axes)
    save_panel(fig, 'S3D_NEW_column_depth_representations', pd.DataFrame(rows), [colmet_p, colpair_p], '3D', '初步', '正文')
    paired = paired_all[['analysis', 'representation', 'reference', 'delta_r2_difference', 'ci_low', 'ci_high',
                         'p_two_sided', 'p_noninferiority', 'p_holm_38', 'family']]
    display(paired[paired.representation.isin(idx) & paired.reference.isin(idx)].round(4))

''')

panel('3S-1a', 'Whole cortex, raw vs adjusted', '全皮层：MD 剖面、与厚度的空间相关、空间 SD，调整前后',
      '`figure3A_whole_cortex_group_profile.csv`; `derived/figure3D_whole_cortex_adjusted_group_profile.csv`, `figure3D_whole_cortex_spatial_metrics_group.csv`, '
      '`figure3D_subject_whole_cortex_spatial_metrics.csv`（`compute_whole_cortex_adjusted_profile.py`）',
      '最终', '补充', '新增（方法同 `figure3_panel_a_plot.py::whole_cortex_profiles`）',
      'Effect of thickness adjustment on the whole cortex (*n* = 313). **a**, whole-cortex MD–depth profile before (solid) and after (dashed) adjustment; '
      'the curves coincide by construction, because the adjustment (MD − β_depth × (thickness − participant mean thickness)) averages to zero over '
      'each participant\'s vertices. **b**, within-participant spatial Pearson *r* between MD and cortical thickness across vertices at each depth. '
      '**c**, change in the within-participant spatial SD of MD across vertices after adjustment (%). Lines, mean across participants; '
      'bands, 95% *t* CI of the mean.')
code(r'''
# 3S-1a — whole cortex: profile (a), spatial r with thickness (b), % change in spatial SD (c).
T3 = F3 / 'tables'
wraw_p, wadj_p = T3 / 'figure3A_whole_cortex_group_profile.csv', HERE / 'derived/figure3D_whole_cortex_adjusted_group_profile.csv'
sg_p, ss_p = HERE / 'derived/figure3D_whole_cortex_spatial_metrics_group.csv', HERE / 'derived/figure3D_subject_whole_cortex_spatial_metrics.csv'
WHOLE_COLOR = PALETTE['blue']
if sources_ok(wraw_p, wadj_p, sg_p, ss_p):
    sg, ss = pd.read_csv(sg_p), pd.read_csv(ss_p)
    fig, axes = subplots('double', 52, 1, 3)
    ax = axes[0]
    for key, path, lab in [('raw', wraw_p, 'Before adjustment'), ('adjusted', wadj_p, 'After adjustment')]:
        t = pd.read_csv(path)
        st = {**PROFILE_STYLES[key], 'color': WHOLE_COLOR}
        ax.plot(t.normalized_depth, t.mean_md, markevery=4, label=lab, **st)
        ax.fill_between(t.normalized_depth, t.ci95_lower, t.ci95_upper, color=WHOLE_COLOR, alpha=.12, lw=0)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v * 1e3:.2f}'))
    ax.set(ylabel='MD (µm²/ms)'); ax.legend(loc='upper right')
    ax = axes[1]
    for key, lab in [('raw', 'Before adjustment'), ('adjusted', 'After adjustment')]:
        g = sg[(sg.metric == 'r_thickness') & (sg.version == key)].sort_values('depth_index')
        st = {**PROFILE_STYLES[key], 'color': WHOLE_COLOR}
        ax.plot(g.normalized_depth, g['mean'], markevery=4, label=lab, **st)
        ax.fill_between(g.normalized_depth, g.ci95_lower, g.ci95_upper, color=WHOLE_COLOR, alpha=.12, lw=0)
    ref_line(ax); ax.set(ylabel='Spatial $r$ (MD vs thickness)')
    ax = axes[2]
    w = ss.pivot_table(index=['subject_id', 'depth_index'], columns='version', values='spatial_sd').reset_index()
    w['pct'] = 100 * (w.adjusted / w.raw - 1)
    from scipy.stats import t as _t
    g = w.groupby('depth_index').pct.agg(['mean', 'std', 'count']).reset_index()
    h = _t.ppf(.975, g['count'] - 1) * g['std'] / np.sqrt(g['count'])
    x = g.depth_index / 20
    ax.plot(x, g['mean'], color=WHOLE_COLOR, marker='o', markevery=4)
    ax.fill_between(x, g['mean'] - h, g['mean'] + h, color=WHOLE_COLOR, alpha=.12, lw=0)
    ref_line(ax); ax.set(ylabel='Change in spatial SD (%)')
    for ax in axes: ax.set(xlim=(0, 1), xlabel=DEPTH_LABEL)
    panel_labels(fig, axes)
    save_panel(fig, 'S3S1a_Fig3_whole_cortex_raw_adjusted', sg, [wraw_p, wadj_p, sg_p, ss_p], '3S-1a', '最终', '补充')
''')

panel('3S-1b', 'Example regions, raw vs adjusted', '三个示例脑区（厚度 P10/P50/P90）调整前后的剖面',
      '`figure3A_bilateral_group_profiles_ci95.csv`, `figure3D_bilateral_adjusted_group_profiles_ci95.csv`, `figure3A_region_thickness_ranking.csv`',
      '待完成', '补充', '重画（迁移 `figure3_panel_a_plot.py::draw_regional_profiles` 与 `figure3_region_effect_plot.py`，改为调整前后对比）',
      'Group-mean MD–depth profiles for three regions at the 10th, 50th and 90th percentile of regional thickness, before (solid) and after (dashed) '
      'thickness adjustment. Bands, 95% *t* CI of the across-participant mean. All panels share the *y* axis. *n* = 313. '
      'Uses the original Fig 3 regional adjustment; to be replaced by the task 4 local adjustment.')
code(r'''
# 3S-1b — profile drawing migrated from figure3/computation/figure3_panel_a_plot.py (draw_regional_profiles, REGION_STYLES)
# and raw/adjusted styles from figure3_region_effect_plot.py (PROFILE_STYLES). One panel per region, shared y.
raw_p, adj_p, rank_p = T3 / 'figure3A_bilateral_group_profiles_ci95.csv', T3 / 'figure3D_bilateral_adjusted_group_profiles_ci95.csv', T3 / 'figure3A_region_thickness_ranking.csv'
if sources_ok(raw_p, adj_p, rank_p):
    raw, adj, rank = pd.read_csv(raw_p), pd.read_csv(adj_p), pd.read_csv(rank_p)
    sel = rank[rank.selected_for_figure3.astype(str).eq('True')].sort_values('target_percentile')
    fig, axes = subplots('double', 50, 1, len(sel), sharey=True)
    out = []
    for ax, row in zip(axes, sel.itertuples()):
        for key, table, lab in [('raw', raw, 'Before adjustment'), ('adjusted', adj, 'After adjustment')]:
            t = table[table.region.eq(row.region_name)].sort_values('depth_index')
            st = {**PROFILE_STYLES[key], 'color': REGION_STYLES[row.selected_level]['color']}
            ax.plot(t.normalized_depth, t.mean_md, markevery=4, label=lab, **st)
            ax.fill_between(t.normalized_depth, t.ci95_lower, t.ci95_upper, color=st['color'], alpha=.12, lw=0)
            out.append(t.assign(version=key))
        ax.text(.03, .97, f'P{int(row.target_percentile)}: {row.region_name} ({row.group_mean_thickness:.2f} mm)',
                transform=ax.transAxes, ha='left', va='top', fontsize=6)
        ax.set(xlim=(0, 1), xlabel=DEPTH_LABEL)
    axes[0].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v * 1e3:.2f}'))
    axes[0].set_ylabel('MD (µm²/ms)')
    axes[-1].legend(loc='lower right')
    panel_labels(fig, axes)
    save_panel(fig, 'S3S1b_Fig3_example_regions_raw_adjusted', pd.concat(out), [raw_p, adj_p, rank_p], '3S-1b', '待完成', '补充')
''')

panel('3S-2', 'Component–thickness association and retention', '成分得分与厚度、成分保留曲线（原 Fig 3C、3D）',
      '`pc1_pc2_thickness/subject_thickness_pc1_pc2_correlations.csv`, `component_correlation_summary.csv`, `figure3D_fixed_component_*`',
      '最终', '补充', '复制（迁移 `compute_fixed_component_tracking.py::plot_thickness_associations / violin_with_ci`）',
      '**a**, within-participant spatial Spearman ρ between thickness and fixed PC1/PC2 scores (original Fig 3 PCA). '
      '**b**, spatial correlation between raw and thickness-adjusted scores; **c**, adjusted / raw spatial SD. Violins, participants; '
      'open circle and bar, median and 95% bootstrap CI (10,000 resamples). *n* = 313. Original two-component Fig 3 PCA basis.')
code(r'''
# 3S-2 — migrated from figure3/computation/compute_fixed_component_tracking.py (plot_thickness_associations, violin_with_ci).
thick_subj_p, thick_sum_p = F3 / 'pc1_pc2_thickness/subject_thickness_pc1_pc2_correlations.csv', F3 / 'pc1_pc2_thickness/component_correlation_summary.csv'
ret_subj_p, ret_sum_p = F3 / 'tables/figure3D_fixed_component_subject_retention.csv', F3 / 'tables/figure3D_fixed_component_retention_summary.csv'
CI_KW = dict()
if sources_ok(thick_subj_p, thick_sum_p, ret_subj_p, ret_sum_p):
    subjects, summary = pd.read_csv(thick_subj_p), pd.read_csv(thick_sum_p)
    rtable, rsummary = pd.read_csv(ret_subj_p), pd.read_csv(ret_sum_p)
    colors = (PALETTE['blue'], PALETTE['orange'])
    fig, axes = subplots('double', 50, 1, 3)
    ax = axes[0]
    for pos, (comp, col) in enumerate((('PC1', 'rho_thickness_pc1'), ('PC2', 'rho_thickness_pc2'))):
        subject_violin(ax, subjects[col].to_numpy(float), position=pos, color=colors[pos], single_group=False, showfliers=False, width=.5)
        r = summary.loc[summary.component.eq(comp)].iloc[0]
        point_ci(ax, pos, r.median_rho, r.median_rho_ci95_lower, r.median_rho_ci95_upper, color=colors[pos], **CI_KW)
    ref_line(ax)
    ax.set(xticks=[0, 1], xticklabels=['PC1', 'PC2'], ylabel='Spatial Spearman ρ with thickness', xlim=(-.5, 1.5))
    for ax, metric, ylabel in [(axes[1], 'spatial_correlation_raw_adjusted', 'Raw–adjusted spatial $r$'),
                               (axes[2], 'adjusted_to_raw_sd_ratio', 'Adjusted / raw spatial SD')]:
        for pos, comp in enumerate(('PC1', 'PC2')):
            subject_violin(ax, rtable.loc[rtable.component.eq(comp), metric].to_numpy(float), position=pos, color=colors[pos],
                           single_group=False, showfliers=False, width=.5)
            r = rsummary.loc[rsummary.component.eq(comp) & rsummary.metric.eq(metric)].iloc[0]
            point_ci(ax, pos, r['median'], r.ci95_lower, r.ci95_upper, color=colors[pos], **CI_KW)
        ref_line(ax, 1)
        ax.set(xticks=[0, 1], xticklabels=['PC1', 'PC2'], ylabel=ylabel, xlim=(-.5, 1.5))
    for ax in axes: thin_lines(ax)
    panel_labels(fig, axes)
    save_panel(fig, 'S3S2_Fig3CD_thickness_retention', rsummary, [thick_subj_p, thick_sum_p, ret_subj_p, ret_sum_p], '3S-2', '最终', '补充')
''')

panel('3S-3', 'All increments (table)', '全部增量表（含区域水平、PCA-3）', '`paired_delta_r2_comparisons.csv`', '初步', '补充表', '新增',
      'Supplementary table: paired ΔR² differences with 95% CI and Holm-adjusted *p* (38-test family).')
code(r'''
if sources_ok(pair_p):
    pr = read_pair(pair_p)
    keep = [('R-col-mean', 'R-reg-mean'), ('R-reg-prof', 'R-reg-mean'), ('R-col-full', 'R-reg-prof'), ('R-col-full', 'R-reg-mean'),
            ('R-col-pca-3', 'R-reg-mean'), ('R-col-pca-3', 'R-col-full')]
    t = pr[[ (a, b) in keep for a, b in zip(pr.representation, pr.reference)]][
        ['analysis', 'representation', 'reference', 'test', 'delta_r2_difference', 'ci_low', 'ci_high', 'p_holm_38']].assign(family='Holm 38')
    ex = read_colpair(colpair_p).query("representation != 'R-col-pca-3'").assign(test='two-sided (descriptive)')
    t = pd.concat([t, ex[['analysis', 'representation', 'reference', 'test', 'delta_r2_difference', 'ci_low', 'ci_high', 'p_two_sided', 'p_noninferiority', 'family']]],
                  ignore_index=True).round(4)
    t.to_csv(FIG / 'S3S3_NEW_increment_table.csv', index=False); register('3S-3', 'S3S3_NEW_increment_table.csv', '初步', '补充表', [pair_p, colpair_p])
    display(t)
''')

md('### 第 3 节结果摘要（英文，可直接用于正文；数值运行时从输出文件读取）')
code(r'''
def _ci(r, d=3):
    return f"{r.delta_r2_difference:+.{d}f} [{r.ci_low:+.{d}f}, {r.ci_high:+.{d}f}]"
fam = read_pair(pair_p); exl = read_colpair(colpair_p)
def _get(df, a, x, ref):
    return df[(df.analysis == a) & (df.representation == x) & (df.reference == ref)].iloc[0]
rep = read_rep(rep_p)
lines = []
for a, lab in [('primary', 'In the primary analysis'), ('thickness_adjusted', 'After global thickness adjustment')]:
    r = rep[rep.analysis.eq(a)].set_index('representation')
    mk = lambda k: f"{r.loc[k].delta_r2:.3f} [{r.loc[k].delta_r2_ci_low:.3f}, {r.loc[k].delta_r2_ci_high:.3f}]"
    dc, pc, sx = _get(exl, a, 'R-col-full', 'R-col-mean'), _get(fam, a, 'R-col-pca-3', 'R-col-full'), _get(exl, a, 'R-col-pts-6', 'R-col-full')
    lines.append(f"{lab}, ΔR² was {mk('R-col-mean')} for the ico4 column mean, {mk('R-col-full')} for the 21-depth column profile and "
                 f"{mk('R-col-pca-3')} for PCA-3. Adding the depth profile on top of the column mean changed ΔR² by {_ci(dc)} "
                 f"(descriptive; two-sided bootstrap p = {dc.p_two_sided:.4f}); PCA-3 relative to 21 depths: {_ci(pc, 4)} (non-inferiority margin −0.01, Holm p = {pc.p_holm_38:.4f}); "
                 f"6 depths relative to 21 depths: {_ci(sx, 4)} (descriptive; non-inferiority margin −0.01, p = {sx.p_noninferiority:.4f}; two-sided p = {sx.p_two_sided:.4f}).")
inc = exl[exl.representation.eq('R-col-full')].set_index('analysis')
both = all(inc.loc[a, 'ci_low'] < 0 < inc.loc[a, 'ci_high'] for a in ('primary', 'thickness_adjusted'))
lines.append('Both column-level depth-gain CIs include 0.' if both else 'At least one column-level depth-gain CI excludes 0.')
display(Markdown('\n\n'.join(lines)))
''')

# =============================================================== section 4
md('## 第 4 节　规范建模')

panel('4A', 'Model selection', '池化、t 分布的 ΔMLL', '`pca_n/young_loo_mll_differences.csv`', '最终', '正文', '新增（PCA 版本）',
      'Young leave-one-out mean log-likelihood difference relative to the selected model C1 (pooled slopes and log variance, predictive *t*). '
      'C2, unpooled; C3, normal predictive. Negative values favour C1. Points, estimates; bars, 95% CI. *n* = 37 young CN.')
code(r'''
d_p = PN / 'young_loo_mll_differences.csv'
LAB = {'C2 - C1': 'Unpooled − pooled\n(C2 − C1)', 'C3 - C1': 'Normal − t predictive\n(C3 − C1)'}
if sources_ok(d_p):
    dm = pd.read_csv(d_p)
    fig, (ax,) = subplots('single', 32)
    for i, (r, c) in enumerate(zip(dm.itertuples(), [PALETTE['blue'], PALETTE['orange']])):
        point_ci(ax, r.estimate, i, r.ci_low, r.ci_high, horizontal=True, color=c)
        ax.text(1.0, i, f'{r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]', transform=ax.get_yaxis_transform(), va='center', fontsize=6)
    ref_line(ax, 0, 'v')
    ax.set(yticks=range(len(dm)), yticklabels=[LAB.get(c, c) for c in dm.comparison], xlabel='ΔMLL (nats per value)', ylim=(-.6, len(dm) - .4))
    ax.invert_yaxis()
    save_panel(fig, 'S4A_NEW_model_selection_dmll', dm, [d_p], '4A', '最终', '正文')
''')

panel('4B', 'Young calibration', '每个 PC 的覆盖率（年轻组留一法）', '`pca_n/young_loo_calibration_by_pc.csv`', '最终', '正文', '新增（方法同原 Fig 6B）',
      'Calibration in young CN leave-one-out predictions: proportion of node values within ±2 of the predictive distribution, for each PC and candidate model. '
      'Dashed line, nominal 95.45%. Z distributions / QQ plots are not saved and are therefore not shown.')
code(r'''
yc_p = PN / 'young_loo_calibration_by_pc.csv'
CAND = {'C1': dict(color=PALETTE['blue'], marker='o'), 'C2': dict(color=PALETTE['gray'], marker='o'), 'C3': dict(color=PALETTE['orange'], marker='o')}
COVERAGE_YLIM = (93, 98)      # shared with 4C
if sources_ok(yc_p):
    yc = pd.read_csv(yc_p)
    fig, (ax,) = subplots('single', 45)
    for k, (cand, st) in enumerate(CAND.items()):
        g = yc[yc.candidate.eq(cand)].sort_values('pc')
        ax.plot(g.pc + (k - 1) * .15, 100 * g.coverage_pm2, ls='none', ms=MS, label=cand, mfc=st['color'], mec=st['color'], **st)
    ref_line(ax, 95.45)
    ax.set(xticks=[1, 2, 3], xticklabels=['PC1', 'PC2', 'PC3'], ylabel='±2 coverage (%)', ylim=COVERAGE_YLIM, xlim=(.5, 3.5))
    ax.legend(ncol=3, loc='lower center')
    save_panel(fig, 'S4B_NEW_young_calibration', yc, [yc_p], '4B', '最终', '正文')
''')

panel('4C', 'Z2 stratified calibration', '3 年龄段 × 3 PC 的覆盖率热图', '`pca_n/older_z_calibration_by_ageband_pc.csv`', '最终', '正文', '新增',
      'Calibration of the selected Z2 model in older CN by age band and PC: ±2 coverage (%) in each stratum (nominal 95.45%); '
      'colour scale centred on the nominal value. *n* per band in the axis labels.')
code(r'''
oz_p = PN / 'older_z_calibration_by_ageband_pc.csv'
HALF_RANGE = 2.0     # colour range = 95.45 ± HALF_RANGE (%)
if sources_ok(oz_p):
    oz = pd.read_csv(oz_p)
    bands = list(dict.fromkeys(oz.age_band))
    M = oz.pivot(index='age_band', columns='pc', values='coverage_pm2').loc[bands] * 100
    nband = oz.groupby('age_band').n_participants.first().loc[bands]
    fig = make_figure('single', 45)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, .05])
    ax = fig.add_subplot(gs[0])
    norm = mpl.colors.TwoSlopeNorm(vmin=95.45 - HALF_RANGE, vcenter=95.45, vmax=95.45 + HALF_RANGE)
    im = ax.imshow(M.to_numpy(), cmap=CMAP_DIVERGING, norm=norm, aspect='auto')
    for (i, j), val in np.ndenumerate(M.to_numpy()):
        ax.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=6)
    ax.set(xticks=range(M.shape[1]), xticklabels=[f'PC{c}' for c in M.columns], yticks=range(len(bands)),
           yticklabels=[f"{b.replace('-', '–')} ($n$ = {n})" for b, n in nband.items()], ylabel='Age band (years)')
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1])); cb.set_label('±2 coverage (%)'); cb.outline.set_linewidth(.5)
    save_panel(fig, 'S4C_NEW_z2_strata_calibration', oz, [oz_p], '4C', '最终', '正文')
''')

panel('4D', 'Normative age curves', '三个区域，按 PC 和 3 个深度带', 'Z2 模型', '待完成', '正文', '新增', 'Normative centiles by age.')
code(r'''
pending('4D', '待完成', '正文', 'Regional Z2 centile curves are not saved.')
''')

panel('4S-1', 'PCA-N vs M01u (table)', '模型选择对照表', '`pca_n/young_loo_mll.csv`; `task4_log_a1/model_mll.csv`, `delta_mll.csv`', '最终', '补充表', '新增',
      'Supplementary table: leave-one-out MLL of PCA-N candidates and of the original depth-wise models (M01u).')
code(r'''
pm_p, mm_p, dl_p = PN / 'young_loo_mll.csv', F6 / 'task4_log_a1/model_mll.csv', F6 / 'task4_log_a1/delta_mll.csv'
if sources_ok(pm_p, mm_p, dl_p):
    t1 = pd.read_csv(pm_p).assign(family='PCA-N'); t2 = pd.read_csv(mm_p).assign(family='M01u (depth-wise)')
    display(t1.round(4)); display(t2.round(4)); display(pd.read_csv(dl_p).round(4))
    pd.concat([t1, t2]).to_csv(FIG / 'S4S1_NEW_model_comparison_table.csv', index=False)
    register('4S-1', 'S4S1_NEW_model_comparison_table.csv', '最终', '补充表', [pm_p, mm_p, dl_p])
''')

panel('4S-2', 'Projection residual', '投影残差：分布、年龄斜率、所在深度',
      '`pca_n/projection_residual_distribution.csv`, `projection_residual_by_depth.csv`, `projection_residual_age_slope_older.csv`',
      '最终', '补充', '新增',
      '**a**, quantiles of the per-participant projection residual (variance outside PC1–PC3) in young (leave-one-out) and older CN. '
      '**b**, mean squared residual by depth. Age slope of the residual in older CN (per decade, 95% CI, *n* = 156) is given in **a**.')
code(r'''
rd_p, rz_p, rs_p = PN / 'projection_residual_distribution.csv', PN / 'projection_residual_by_depth.csv', PN / 'projection_residual_age_slope_older.csv'
GROUPS = {'young_loo': dict(color=PALETTE['blue'], ls='-', marker='o', label='Young CN (LOO)'),
          'older': dict(color=PALETTE['orange'], ls='-', marker='o', label='Older CN')}
if sources_ok(rd_p, rz_p, rs_p):
    rd, rz, rs = pd.read_csv(rd_p), pd.read_csv(rz_p), pd.read_csv(rs_p).iloc[0]
    fig, axes = subplots('double', 50, 1, 2)
    for g, st in GROUPS.items():
        q = rd[rd.group.str.startswith(g.split('_')[0])]
        if len(q): axes[0].plot(q['quantile'], q['value'], ms=MS, **st)
    axes[0].set(xlabel='Quantile', ylabel='Projection residual')
    axes[0].text(.03, .97, f'Older CN age slope: {rs.slope_per_decade:.4f} per decade\n[{rs.ci_low:.4f}, {rs.ci_high:.4f}], $n$ = {int(rs.n)}',
                 transform=axes[0].transAxes, va='top', fontsize=6)
    axes[0].legend(loc='lower right')
    d = rz.depth_index / rz.depth_index.max()
    axes[1].plot(d, rz.young_loo_mean_sq, ms=MS, **{k: v for k, v in GROUPS['young_loo'].items()})
    axes[1].plot(d, rz.older_mean_sq, ms=MS, **GROUPS['older'])
    axes[1].set(xlabel=DEPTH_LABEL, ylabel='Mean squared residual', xlim=(0, 1))
    panel_labels(fig, axes)
    save_panel(fig, 'S4S2_NEW_projection_residual', rz, [rd_p, rz_p, rs_p], '4S-2', '最终', '补充')
''')

# =============================================================== section 5
md('## 第 5 节　衰老')

panel('5A-0', 'PC shapes', 'PC1–PC3 的深度形状（PCA-N 年轻组载荷），用于解读 5A–5G 中各 PC 的含义',
      '`figure6_modeling/outputs/pca_n/basis_loadings.csv`, `variance_explained.csv`', '初步', '正文',
      '新增（载荷画法与 3B 相同）',
      'Depth shapes of PC1–PC3: loadings of the young-reference PCA basis (PCA-N, *n* = 37 young CN) across relative cortical depth '
      '(0 = pial); lines join the 21 sampled depths (no smoothing); labels give variance explained. Light shading: outer (20–35%) and inner (65–80%) depth-contrast bands (5E); darker shading (PV), 0–10% depth, where the partial-volume simulation produces its effect (5F). A positive change in a PC score means MD changes along this shape: PC1, '
      'whole-column level (all loadings positive, larger near the pial surface); PC2, outer vs inner (positive = higher MD in outer than inner cortex; stored PC2 sign reversed for display); PC3, '
      'both ends vs mid-depth (positive = higher MD at the pial and white-matter ends than at 20–60% depth). Same data as 3B.')
code(r'''
# 5A-0 — loadings plot (draw_loadings, shared with 3B).
b_p, v_p = PN / 'basis_loadings.csv', PN / 'variance_explained.csv'
PC_SIGN = {'PC1': 1, 'PC2': -1, 'PC3': 1}
if sources_ok(b_p, v_p):
    b = pd.read_csv(b_p); v = pd.read_csv(v_p)
    depth = b.depth_index / b.depth_index.max()
    assert b.PC2.iloc[0] * PC_SIGN['PC2'] > b.PC2.iloc[-1] * PC_SIGN['PC2'], 'check PC2 orientation'
    vf = dict(zip(v.component, v.variance_fraction))
    fig = make_figure('single', WIDTH_MM[JOURNAL]['single'] / 1.6)
    ax = fig.add_subplot()
    draw_loadings(ax, b, v, PC_SIGN)
    save_panel(fig, 'S5A0_NEW_pc_shapes', b.assign(PC2_display=PC_SIGN['PC2'] * b.PC2), [b_p, v_p], '5A-0', '初步', '正文')
''')

panel('5A', 'Ageing trajectory in T units: model curve and age-band T', 'Z2 年龄轨迹（T 当量）与各年龄段实际平均 T，每个 PC 一个面板',
      '`aging_T/a8_whole_cortex_trajectory_Teq_point.csv`（`run_a8_teq_point.py`）, `a1_ageband_point_estimates.csv`', '初步', '正文',
      '新增（合并原 5A 与 5B 的 PC 部分）',
      'Whole-cortex ageing trajectories of PC1–PC3 relative to the young CN reference. Line, Z2 model mean trajectory fitted to all CN (*n* = 193), '
      'expressed in T-equivalent units (node-wise (μ(age) − young mean) / young SD, averaged over nodes); open circles, mean T of participants in each '
      'age band (young leave-one-out reference model, *n* per band on the axis), plotted at the band midpoint. Shaded, 55–75 years (interval of the Δ maps). '
      'Point estimates; bootstrap 95% CIs pending. The two quantities use slightly different references (T: young model adjusted for sex and local thickness, '
      'predictive scale), so close agreement is a consistency check, not an identity. PC2: positive = higher MD in outer than inner cortex.')
code(r"""
teq_p, a1_p = NPC / 'aging_T/a8_whole_cortex_trajectory_Teq_point.csv', NPC / 'aging_T/a1_ageband_point_estimates.csv'
T_YLIM = None          # shared y range across PCs; None = automatic shared
if sources_ok(teq_p, a1_p):
    teq, a1 = pd.read_csv(teq_p), pd.read_csv(a1_p)
    bands = list(dict.fromkeys(a1.age_band))
    mid = {b: np.mean([float(x) for x in b.split('-')]) for b in bands}
    fig, axes = subplots('double', 50, 1, 3, sharey=True)
    for ax, (pc, st) in zip(axes, PC_STYLE.items()):
        ax.axvspan(55, 75, color='0.5', alpha=.08, lw=0)
        ax.plot(teq.age, teq[pc], color=st['color'], label='Z2 model (all CN)')
        g = a1[a1.pc.eq(int(pc[-1]))].set_index('age_band').loc[bands]
        point_ci(ax, [mid[b] for b in bands], g.mean_T, color=st['color'], label='Age-band mean T')   # CI pending
        ref_line(ax)
        ax.set(xlabel='Age (years)')
        ax.text(.03, .97, pc, transform=ax.transAxes, ha='left', va='top', fontsize=7)
    axes[0].set_ylabel('Deviation from young CN (T)')
    if T_YLIM: axes[0].set_ylim(*T_YLIM)
    axes[0].legend(loc='center left', fontsize=5.5)
    panel_labels(fig, axes)
    save_panel(fig, 'S5A_NEW_trajectory_T_units', teq, [teq_p, a1_p], '5A', '初步', '正文')
""")

panel('5B', 'Depth-specific ageing', '深度带重建：相对年轻组的 Δ log MD', '`aging_T/a8_depth_trajectory_delta_young_point.csv`（`run_a8_teq_point.py`）',
      '初步', '正文', '新增（A8 深度重建）',
      'Depth-specific ageing: Z2 model trajectory of 3-PC reconstructed log MD in outer (0–30% depth), middle and inner bands, expressed as the difference from '
      'the young-group mean of the same reconstruction (Δ log MD; ×100 ≈ % change). *n* = 193 CN. Point estimates; bootstrap CIs pending. Shaded, 55–75 years.')
code(r"""
dd_p = NPC / 'aging_T/a8_depth_trajectory_delta_young_point.csv'
if sources_ok(dd_p):
    dd = pd.read_csv(dd_p)
    fig, (ax,) = subplots('single', 50)
    ax.axvspan(55, 75, color='0.5', alpha=.08, lw=0)
    for band, st in BAND_STYLE.items():
        ax.plot(dd.age, dd[band], color=st['color'], label=band.capitalize())
    ref_line(ax)
    ax.set(xlabel='Age (years)', ylabel='Δ log MD vs young CN'); ax.legend(loc='upper left')
    save_panel(fig, 'S5B_NEW_depth_delta_logMD', dd, [dd_p], '5B', '初步', '正文')
""")

panel('5C', '55→75 change maps', '55→75 岁节点 Δ，发散色标；另有三个 PC 共用 ±0.6 的版本',
      '`aging_T/a8_node_delta_point.csv`; `aging_T/build_5c_maps.py`', '初步', '正文', '新增（A8）',
      'Node-level 55-to-75-year change in T-equivalent units on the fsaverage4 inflated surface, shown as point estimates without node-level inference. Diverging colour scales are symmetric around zero; one version uses a separate 98th-percentile limit per PC and another uses ±0.6 for all PCs. The medial wall and excluded or unavailable nodes are flat #EEEEEE (no data). Views, layout and rendering follow 5D. PC2 and PC3 may be affected by partial volume (Fig. 5F); estimates near the medial wall may be affected by excluded nodes. Thin black outlines for spatially coherent negative-CI nodes await completion of the C-part check.')
md('''**5C 图像（节点水平点估计，未做节点水平推断）**

![5C per-PC diverging scales](../normative_pcan/aging_T/FigS_A8_5C_node_maps.png)

[逐 PC 色标 PDF](../normative_pcan/aging_T/FigS_A8_5C_node_maps.pdf) · [共用 ±0.6 色标 PDF](../normative_pcan/aging_T/FigS_A8_5C_node_maps_common_0p6.pdf)

![5C common ±0.6 diverging scale](../normative_pcan/aging_T/FigS_A8_5C_node_maps_common_0p6.png)

色标标签统一为“Δ55→75 (T equivalent)”。内侧壁及未覆盖节点为平涂 `#EEEEEE`，图例标“无数据”。负值计算核查见 `aging_T/5C_NEGATIVE_VALUE_AUDIT.md`。C 部分检查完成后，再对 CI 完全小于 0 且成片的节点加细黑圈线。
''')

panel('5D', 'DK regional inference', 'DK 68 区域 Δ(55→75)：BH-FDR q < 0.05 的区域着色，其余灰色',
      '`aging_T/a8_dk68_inference.csv`（`run_a8_bootstrap.py` + `summarize_a8_bootstrap.py`）; fsaverage6 `?h.aparc.annot`, `?h.cortex.label`',
      '最终', '正文', '新增（A8 区域推断）',
      'Regional change from 55 to 75 years (A8, T-equivalent units) for 68 DK regions × PC1–PC3, drawn on the fsaverage6 inflated surface: each region’s value is assigned to all its vertices in ?h.aparc.annot; borders follow the annotation; medial wall from ?h.cortex.label. '
      'Main text: left hemisphere, lateral and medial views; full four-view version (S5D_NEW_dk68_fdr_maps_full) for the supplement. '
      'Coloured (thin dark-gray borders): BH-FDR q < 0.05 across 204 tests (two-sided bootstrap-tail p, 2,000 stratified replicates); '
      'all significant Δ are positive, so a sequential scale from 0 is used (magma_r, lightest segment removed), shared by the three PCs. '
      'Light gray: q ≥ 0.05; very light gray: medial wall / no data. '
      'PC2: positive = higher MD in outer than inner cortex. The partial-volume simulation (5F) reproduces most of the PC2 and PC3 ageing effect, '
      'so the PC2 and PC3 maps should not be read as tissue change alone.')
code(r'''
dk_p = NPC / 'aging_T/a8_dk68_inference.csv'
annot_p = [FSAVERAGE6 / f'label/{h}.{k}' for h in ('lh', 'rh') for k in ('aparc.annot', 'cortex.label')]
if sources_ok(dk_p):
    dk = pd.read_csv(dk_p)
    rows, vmaxes = [], {}
    for pc in PC_STYLE:
        d = dk[dk.pc.eq(int(pc[-1]))].set_index('region')
        val = d.delta_T_equivalent.where(d.significant_q05)
        assert (val.dropna() > 0).all() and len(val) == 68
        rows.append((pc, val.to_dict()))
        vmaxes[pc] = float(np.nanmax(val))
    vmax = max(vmaxes.values())    # one colour scale for all three PCs
    fig = region_sig_rows(rows, vmax, 'Δ 55→75 (T)', views=[('lh', 'lateral'), ('lh', 'medial')], width='medium', height_mm=95)
    save_panel(fig, 'S5D_NEW_dk68_fdr_maps', dk, [dk_p, *annot_p], '5D', '最终', '正文')
    fig = region_sig_rows(rows, vmax, 'Δ 55→75 (T)')
    save_panel(fig, 'S5D_NEW_dk68_fdr_maps_full', dk, [dk_p, *annot_p])
    display(dk.groupby('pc').agg(n_significant=('significant_q05', 'sum'), n_regions=('region', 'size'),
                                 median_delta=('delta_T_equivalent', 'median')))
''')

md('''#### 5D 补充图与补充表：DK 区域统计

![FigS_A8_DK_forest](../normative_pcan/aging_T/FigS_A8_DK_forest.png)

[PDF](../normative_pcan/aging_T/FigS_A8_DK_forest.pdf) · [补充表 CSV](../normative_pcan/aging_T/TableS_A8_DK68.csv) · [补充表 Excel](../normative_pcan/aging_T/TableS_A8_DK68.xlsx) · [完整图注与 DK 缩写对照](../normative_pcan/aging_T/FigS_A8_DK_forest.caption.md)

**图注要点：** 34 个 DK 区域、左右半球共 68 行；PC1–PC3 的 Δ55→75、2,000 次分层 bootstrap 95% CI，204 项 BH-FDR q。圆点为左半球，三角为右半球，实心为 q < 0.05。右列为 V2 双侧 DK 区域深度对比模型 A 的 β_sim/β_obs 点估计。负值在零点以空心圆截断显示；缺失时留空。本次 34 个区域均有数据。PC1/PC2/PC3 分别表示整体水平、外层−内层、两端−中间。详细图注含全部 DK 缩写全称。
''')

panel('5E', 'Depth contrast', '深度对比：模型 A/B，深度带移动前后', '`figure6_modeling/outputs/depth_contrast_r9/whole_cortex_fits.csv`, `whole_cortex_comparisons.csv`',
      '最终', '正文', '新增（导师提出，原内部编号 R9）',
      'Age effect on the depth contrast (outer − inner MD) in CN (*n* = 193). Model A, age only; model B, adjusted for ribbon-mean MD. '
      'Original and shifted depth-band boundaries. 1 µm²/ms = 10⁻³ mm²/s. Points, estimates; bars, 95% CI. Bootstrap comparisons of A − B in the data table.')
code(r'''
wf_p, wc_p = F6 / 'depth_contrast_r9/whole_cortex_fits.csv', F6 / 'depth_contrast_r9/whole_cortex_comparisons.csv'
MODEL = {'A': 'Model A (age)', 'B': 'Model B (+ ribbon MD)'}
BOUND = {'original': dict(color=PALETTE['blue'], marker='o', label='Original bands'),
         'shifted': dict(color=PALETTE['orange'], marker='o', label='Shifted bands')}
if sources_ok(wf_p, wc_p):
    wf, wc = pd.read_csv(wf_p), pd.read_csv(wc_p)
    fig, (ax,) = subplots('single', 40)
    for i, mdl in enumerate(MODEL):
        for k, (bd, st) in enumerate(BOUND.items()):
            r = wf[(wf.model == mdl) & (wf.boundary == bd)].iloc[0]
            point_ci(ax, r.beta, i + (k - .5) * .3, r.ci_low, r.ci_high, horizontal=True, color=st['color'], marker=st['marker'],
                     label=st['label'] if i == 0 else None)
    ref_line(ax, 0, 'v')
    ax.set(yticks=range(len(MODEL)), yticklabels=list(MODEL.values()), ylim=(-.6, len(MODEL) - .4),
           xlabel='Age effect on depth contrast (outer − inner)\n(β, µm²/ms per decade)')   # stored in 1e-3 mm²/s (UNIT in depth_contrast_r9.py)
    ax.invert_yaxis(); ax.legend(loc='lower right')
    save_panel(fig, 'S5E_NEW_depth_contrast', wf, [wf_p, wc_p], '5E', '最终', '正文')
    display(wc.round(4))
''')

panel('5F', 'Partial-volume simulation', '部分容积正向模拟（V2）：观测 vs 模拟的年龄效应',
      '`figure6_modeling/outputs/v2_simulation/comparison_whole_cortex.csv`, `posthoc/a_depthwise_age_slopes.csv`, `posthoc/d_a8_unit_matched_delta.csv`, '
      '`posthoc/bc_spatial_correlations.csv`（records: `V2_AMENDMENT_2026-12-06*.md`, `V2_POSTHOC_2026-12-06.md`）',
      '初步', '正文', '新增（V2）',
      'Forward simulation of partial volume with age-invariant tissue diffusivities (FAST fractions, b = 800; primary condition: version A, effective FWHM 2.12 mm, '
      'D_CSF = young ventricular median, blur on MD; 193 CN, 4,517 nodes). **a**, depth-contrast age slopes (R9 models A/B, original and shifted bands), '
      'observed (blue) vs simulated (orange); preregistered rule: non-overlapping CIs with β_obs larger = exceeds partial volume alone. **b**, whole-cortex '
      'Δ(55→75) in T-equivalent units with simulated scores standardized by the observed young SD (post hoc, descriptive; 2,000 paired bootstrap '
      'replicates). **c**, age slope at each of 21 depths (post hoc; 10,000 paired bootstrap replicates). Points/lines, estimates; bars/bands, 95% CI. '
      'D_GM ≈ D_WM, so the simulated effect arises almost entirely from CSF mixing; white-matter mixing produces only small negative slopes below 40% depth. '
      'PC2: positive = higher MD in outer than inner cortex.')
code(r'''
V2 = F6 / 'v2_simulation'
cw_p, a_p, d_p, bc_p = V2 / 'comparison_whole_cortex.csv', V2 / 'posthoc/a_depthwise_age_slopes.csv', V2 / 'posthoc/d_a8_unit_matched_delta.csv', V2 / 'posthoc/bc_spatial_correlations.csv'
PRIMARY = 'A_primary_ventricle_median_primary_md'
OBS_SIM = [('obs', 'Observed', PALETTE['blue']), ('sim', 'Simulated', PALETTE['orange'])]
if sources_ok(cw_p, a_p, d_p, bc_p):
    cw, a, d = pd.read_csv(cw_p), pd.read_csv(a_p), pd.read_csv(d_p)
    q = cw[cw.condition.eq(PRIMARY)].set_index('outcome')
    fig, axes = subplots('double', 55, 1, 3)
    ax = axes[0]
    R9 = [('R9_A_original', 'A, original'), ('R9_B_original', 'B, original'), ('R9_A_shifted', 'A, shifted'), ('R9_B_shifted', 'B, shifted')]
    for k, (key, lab, col) in enumerate(OBS_SIM):
        for i, (o, _) in enumerate(R9):
            r = q.loc[o]
            point_ci(ax, i + (k - .5) * .3, r[f'beta_{key}'], r[f'{key}_ci_low'], r[f'{key}_ci_high'], color=col, label=lab if i == 0 else None)
    ref_line(ax); ax.set(xticks=range(4), xticklabels=[l for _, l in R9], ylabel='Depth-contrast age slope\n(µm²/ms per decade)')
    ax.tick_params(axis='x', rotation=30); ax.legend(loc='upper right')
    ax = axes[1]
    for k, (key, lab, col) in enumerate(OBS_SIM):
        point_ci(ax, np.arange(3) + (k - .5) * .3, d[f'delta_teq_{key}'], d[f'{key}_ci_low'], d[f'{key}_ci_high'], color=col)
    for j, r in d.iterrows():
        ax.text(j, r[['obs_ci_high', 'sim_ci_high']].max() + .02, f"{100 * r.ratio_sim_over_obs:.0f}%", ha='center', va='bottom', fontsize=5.5)
    ref_line(ax); ax.set(xticks=range(3), xticklabels=['PC1', 'PC2', 'PC3'], ylabel='Δ 55→75 (T, observed young SD)')
    ax = axes[2]
    for key, lab, col in OBS_SIM:
        ax.plot(a.depth_fraction, a[f'beta_{key}'], color=col, label=lab)
        ax.fill_between(a.depth_fraction, a[f'{key}_ci_low'], a[f'{key}_ci_high'], color=col, alpha=.15, lw=0)
    ref_line(ax); ax.set(xlabel='Relative depth (0 = pial)', ylabel='Age slope (µm²/ms per decade)')
    panel_labels(fig, axes)
    save_panel(fig, 'S5F_NEW_partial_volume_simulation', q.reset_index(), [cw_p, a_p, d_p, bc_p], '5F', '初步', '正文')
    t = cw[cw.condition.eq(PRIMARY)].copy()
    flip = t.outcome.eq('PCAN_T_PC2')                                   # PCA-N basis stores PC2 with opposite sign
    for col in ['beta_obs', 'beta_sim']:
        t.loc[flip, col] *= -1
    for a_, b_ in [('obs_ci_low', 'obs_ci_high'), ('sim_ci_low', 'sim_ci_high')]:
        lo, hi = -t.loc[flip, b_].to_numpy(), -t.loc[flip, a_].to_numpy()
        t.loc[flip, a_], t.loc[flip, b_] = lo, hi
    display(Markdown('**Preregistered comparison (primary condition; PCA-N PC2 sign flipped to outer-high positive; PCA-N T slopes use the simulated '
                     "data's own young reference, so simulated and observed T are on different scales)**"))
    display(t[['outcome', 'beta_obs', 'obs_ci_low', 'obs_ci_high', 'beta_sim', 'sim_ci_low', 'sim_ci_high', 'ratio_obs_over_sim', 'ci_overlap',
               'preregistered_wording']].round(4))
    display(Markdown('**Spatial correspondence (post hoc; Spearman, 1,000 spins)**'))
    display(pd.read_csv(bc_p).round(4))
''')

panel('5G', 'Ageing mechanism strata (A9)', '按 CSF 增加量、sulc、曲率分层的 Δ（A9）',
      '`aging_T/a9_quintiles.csv`, `a9_correlations.csv`（`run_a9.py`）', '最终', '正文', '新增（A9）',
      'A8 node Δ(55→75) (T-equivalent) averaged within quintiles of each template-level predictor: outer (0–35%) CSF-fraction age slope, '
      'sulcal depth (sulc) and curvature; 4,687 ico4 nodes, fixed bins. Points, quintile mean; bars, 95% CI from the 2,000 A8 bootstrap replicates. '
      'Spearman correlations with bootstrap CI and spin p (1,000 rotations) in the data table. PC2: positive = higher MD in outer than inner cortex. '
      '**d–f** (post hoc), node-level age slope of the depth contrast (outer 20–35% − inner 65–80% MD; model A: age, sex, local thickness; model B: + local ribbon-mean MD) '
      'in quintiles of the same predictors, 4,517 R9-mask nodes; bars, 95% CI from 2,000 participant bootstrap refits; Spearman correlations and spin p in the second table. '
      'Panels a and d use the FAST-based CSF increase; a surface-based version (SURFACE_CSF_2026-12-06.md, B3) is pending.')
code(r'''
q_p, c_p = NPC / 'aging_T/a9_quintiles.csv', NPC / 'aging_T/a9_correlations.csv'
PRED = [('csf_increase', 'Outer CSF increase'), ('sulc', 'Sulcal depth (sulc)'), ('curv', 'Curvature')]
if sources_ok(q_p, c_p):
    qq, cc = pd.read_csv(q_p), pd.read_csv(c_p)
    fig, axes = subplots('double', 50, 1, 3, sharey=True)
    for ax, (pr, lab) in zip(axes, PRED):
        for k, (pc, st) in enumerate(PC_STYLE.items()):
            g = qq[(qq.predictor == pr) & (qq.pc == int(pc[-1]))].sort_values('quintile')
            point_ci(ax, g.quintile + (k - 1) * .18, g.delta_T_equivalent, g.ci95_low, g.ci95_high, color=st['color'], label=pc)
        ref_line(ax); ax.set(xticks=range(1, 6), xlabel=f'{lab} quintile')
    axes[0].set_ylabel('Δ 55→75 (T)'); axes[0].legend(loc='upper right')
    panel_labels(fig, axes)
    save_panel(fig, 'S5G_NEW_a9_strata', qq, [q_p, c_p], '5G', '最终', '正文')
    display(cc.round(4))

# 5G (second row) — R9 node-level depth-contrast age slopes (models A, B) in the same predictor quintiles
# (post hoc; R9_NODE_STRATA_2026-12-06.md). 4,517 R9-mask nodes; bins fixed within these nodes.
rq_p, rc_p = F6 / 'r9_node_strata/quintiles.csv', F6 / 'r9_node_strata/correlations.csv'
R9_STYLE = {'A': dict(color=PALETTE['blue'], label='Model A (age)'), 'B': dict(color=PALETTE['orange'], label='Model B (+ ribbon MD)')}
if sources_ok(rq_p, rc_p):
    rq, rc = pd.read_csv(rq_p), pd.read_csv(rc_p)
    fig, axes = subplots('double', 50, 1, 3, sharey=True)
    for ax, (pr, lab) in zip(axes, PRED):
        for k, (m, st) in enumerate(R9_STYLE.items()):
            g = rq[(rq.predictor == pr) & (rq.model == m)].sort_values('quintile')
            point_ci(ax, g.quintile + (k - .5) * .2, g.slope, g.ci95_low, g.ci95_high, color=st['color'], label=st['label'])
        ref_line(ax); ax.set(xticks=range(1, 6), xlabel=f'{lab} quintile')
    axes[0].set_ylabel('Depth-contrast age slope\n(µm²/ms per decade)'); axes[0].legend(loc='upper left')
    panel_labels(fig, axes, letters='def')
    save_panel(fig, 'S5G_NEW_r9_strata', rq, [rq_p, rc_p])
    display(rc.round(4))
''')

for pid, title, content, status, place, reason in [
        ('5S-1', 'T node maps and noise floor', 'T 节点地图与噪声底；T 版本的区域推断（A4、A5）', '待完成', '补充', 'A4/A5 (A3 bootstrap) not run.'),
        ('5S-2', 'Within-region patterns', '脑区内模式（N2 及其 T 版本）', '待完成', '补充或正文', 'A7 / N2 not run.'),
        ('5S-3', 'Cytoarchitecture', '细胞构筑分层与聚类（A10）', '待完成', '补充', 'A10 registered; execution deferred by the user.')]:
    panel(pid, title, content, '—', status, place, '新增', '—')
    code(f"pending({pid!r}, {status!r}, {place!r}, {reason!r})")

# =============================================================== section 6
md('## 第 6 节　个体偏离与临床、认知（是否放在本文待定）')

panel('6A', 'Deviation burden by diagnosis', '偏离负荷分布：CN / MCI / AD', '`normative_pcan/clinical_Z/participant_table.csv`', '初步', '待定',
      '新增（迁移旧 Fig 7A 作图代码：`figure7_fixed_fold1_analysis.ipynb` cell 8，数据换为 PCA-N）',
      'Deviation burden (percentage of node × PC values with |Z| > 2) in cohort G by diagnosis. Points, participants; open circle and bar, median and IQR.')
code(r'''
# 6A — drawing migrated from the legacy Fig 7 notebook (jittered participants + median/IQR); data = PCA-N clinical_Z.
part_p = NPC / 'clinical_Z/participant_table.csv'
GROUPS = ['Normal', 'MCI', 'AD']; GLAB = {'Normal': 'CN', 'MCI': 'MCI', 'AD': 'AD'}
GCOL = {'Normal': PALETTE['blue'], 'MCI': PALETTE['orange'], 'AD': PALETTE['red']}
BURDEN_YLIM = None
if sources_ok(part_p):
    pt = pd.read_csv(part_p, dtype={'subject_id': str}); pt = pt[pt.cohort_G.astype(bool)]
    rng = np.random.default_rng(20261110)
    fig, (ax,) = subplots('single', 55)
    for x, g in enumerate(GROUPS):
        v = pt.loc[pt.diagnosis_at_scan.eq(g), 'burden'].to_numpy(float) * 100
        jit = np.linspace(-.16, .16, len(v)) if len(v) > 1 else np.zeros(1); rng.shuffle(jit)
        ax.scatter(x + jit, v, s=3, alpha=.6, color=GCOL[g], lw=0, zorder=2)
        q25, med, q75 = np.quantile(v, [.25, .5, .75])
        ax.errorbar(x + .28, med, yerr=[[med - q25], [q75 - med]], fmt='o', color=GCOL[g], mfc='white', mec=GCOL[g], ms=MS + .5,
                    mew=ERR_LW, elinewidth=ERR_LW, capsize=CAP, capthick=ERR_LW, zorder=5)
        ax.text(x, 1.0, f'$n$ = {len(v)}', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5.5)
    ax.set(xticks=range(3), xticklabels=[GLAB[g] for g in GROUPS], ylabel='Deviation burden (%)', xlim=(-.5, 2.6))
    if BURDEN_YLIM: ax.set_ylim(*BURDEN_YLIM)
    save_panel(fig, 'S6A_Fig7_burden_by_diagnosis', pt[['subject_id', 'diagnosis_at_scan', 'burden']], [part_p], '6A', '初步', '待定')
''')

panel('6B', 'Primary tests', '主要检验森林图（MCI、AD、认知）', '`clinical_Z/primary_results.csv`', '初步', '待定', '新增',
      'Preregistered primary tests. **a**, difference in deviation burden (percentage points) for MCI − CN and AD − CN; **b**, association of global '
      'cognition with burden (per SD). Points, estimates; bars, 95% CI (HC3). Holm-adjusted *p* shown for the three primary tests. *n* = 177 (a), see data table (b).')
code(r'''
prim_p = NPC / 'clinical_Z/primary_results.csv'
if sources_ok(prim_p):
    pr = pd.read_csv(prim_p); pr = pr[pr.analysis.eq('primary')].set_index('test')
    fig = make_figure('single', 40)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1])
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for i, (t, lab, c) in enumerate([('P1a', 'MCI − CN', GCOL['MCI']), ('P1b', 'AD − CN', GCOL['AD'])]):
        r = pr.loc[t]
        point_ci(ax, r.estimate_pp, i, r.ci_low_pp, r.ci_high_pp, horizontal=True, color=c)
        ax.text(1.0, i, f'$p$ (Holm) = {r.p_holm:.2f}', transform=ax.get_yaxis_transform(), va='center', fontsize=5.5)
    ax.set(yticks=[0, 1], yticklabels=['MCI − CN', 'AD − CN'], ylim=(-.6, 1.6), xlabel='Δ burden (percentage points)'); ax.invert_yaxis()
    r = pr.loc['P2']
    point_ci(ax2, r.estimate, 0, r.ci_low, r.ci_high, horizontal=True, color=PALETTE['blue'])
    ax2.text(1.0, 0, f'$p$ (Holm) = {r.p_holm:.3f}', transform=ax2.get_yaxis_transform(), va='center', fontsize=5.5)
    ax2.set(yticks=[0], yticklabels=['Cognition'], ylim=(-.6, .6), xlabel='β per SD burden')
    for a in (ax, ax2): ref_line(a, 0, 'v')
    panel_labels(fig, [ax, ax2])
    save_panel(fig, 'S6B_NEW_primary_tests', pr.reset_index(), [prim_p], '6B', '初步', '待定')
''')

panel('6C', 'Comparison with regional MD and thickness deviations', '与区域 MD、厚度偏离的对照', '`clinical_Z/comparators.csv`', '待完成', '待定',
      '新增（原 Fig 7B 的 PCA 版本）', '—')
code(r'''
pending('6C', '待完成', '待定', 'comparators.csv not found (secondary_column.csv exists: column-burden version of P1a/P1b).', [NPC / 'clinical_Z/comparators.csv'])
''')

panel('6D', 'Individual examples and overlap', '个体示例与重叠图（用 PCA-N 重画）', '`clinical_Z/fig7a_examples.csv`, `z2_pcan.npy`', '待完成', '待定',
      '重画（旧图来自 M01u，不再使用）', '—')
code(r'''
pending('6D', '待完成', '待定', 'To be redrawn from z2_pcan.npy (217 × 4687 × 3) with the brain_row helper once the layout is decided.',
        [NPC / 'clinical_Z/fig7a_examples.csv', NPC / 'clinical_Z/z2_pcan.npy'])
''')

panel('6S', 'Cognitive domains', '认知领域（探索性，未校正）', '`clinical_Z/cognition_domain_results.csv`', '初步', '补充', '新增',
      'Association of deviation burden with domain-specific cognition (standardized β per SD burden; exploratory, uncorrected). Open markers; '
      'bars, 95% CI. Blue, R7-B covariates; orange, additionally adjusted for diagnosis.')
code(r'''
cd_p = NPC / 'clinical_Z/cognition_domain_results.csv'
if sources_ok(cd_p):
    cd = pd.read_csv(cd_p)
    doms = list(dict.fromkeys(cd.domain)); models = list(dict.fromkeys(cd.model))
    fig, (ax,) = subplots('single', 15 + 7 * len(doms))
    for k, (mdl, c, mk) in enumerate(zip(models, [PALETTE['blue'], PALETTE['orange']], ['o', 'o'])):
        g = cd[cd.model.eq(mdl)].set_index('domain').loc[doms]
        point_ci(ax, g.standardized_beta, np.arange(len(doms)) + (k - .5) * .3, g.standardized_ci_low, g.standardized_ci_high,
                 horizontal=True, open_marker=True, color=c, marker=mk, label=mdl)
    ref_line(ax, 0, 'v')
    ax.set(yticks=range(len(doms)), yticklabels=[d.replace('_', ' ') for d in doms], xlabel='Standardized β per SD burden', ylim=(-.6, len(doms) - .4))
    ax.invert_yaxis(); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.25), ncol=2)
    save_panel(fig, 'S6S_NEW_cognitive_domains', cd, [cd_p], '6S', '初步', '补充')
''')

# =============================================================== section 7
md('## 第 7 节　扰动网络\n\n占位，尚未运行。')
code("pending('7', '待完成', '占位', 'Not run yet.')")

# =============================================================== inventory + checks
md('## 图表清单、旧图与导出检查')
code(r'''
# Inventory of all panels (status/placement/file/sources), legacy list, and automatic export checks.
inv = pd.DataFrame(PANELS.values())
inv.to_csv(HERE / 'paper1_revised_figure_inventory.csv', index=False)
display(inv)
legacy = pd.DataFrame({'legacy (not used in main text or supplement)': [
    '旧 Fig 5 MAE 结果', '旧 Fig 7（Warped BLR / 固定折）', '原 Fig 6C 的 M01u T 地图', '原 Fig 3B 只有两个成分的版本']})
display(legacy)

# Checklist items that can be tested from the saved SVGs: no CJK text, no code-like variable names, smallest font size.
cjk = re.compile(r'[一-鿿]'); code_like = re.compile(r'\b[a-z]+_[a-z_]+\b')
rows = []
for svg in sorted(FIG.glob('S*.svg')):
    s = svg.read_text(errors='ignore')
    texts = re.findall(r'>([^<>]+)</text>', s)
    sizes = [float(x) for x in re.findall(r'font-size:\s*([\d.]+)px', s)] + [float(x) for x in re.findall(r'font-size="([\d.]+)"', s)]
    rows.append(dict(file=svg.name, min_font_pt=min(sizes) if sizes else np.nan,   # matplotlib SVG: 1 px = 1 pt (72 dpi)
                     has_cjk=any(cjk.search(t) for t in texts),
                     code_like=';'.join(sorted({m for t in texts for m in code_like.findall(t)}))[:80],
                     text_editable=bool(texts)))
chk = pd.DataFrame(rows); display(chk)
print('Files with text < 5 pt:', chk.loc[chk.min_font_pt < 5, 'file'].tolist())
print('Manual checks remaining: panel labels aligned; comparable panels share ranges; captions include n, CI method, PC2 convention.')
''')

nb = {'cells': cells, 'metadata': {
    'kernelspec': {'display_name': 'cortical_trajectory_analysis', 'language': 'python', 'name': 'cortical_trajectory_analysis'},
    'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'p1-{i:03d}'
(HERE / 'paper1_results_summary.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
print('cells:', len(cells))
