"""Render Figure 3B notebook panels from frozen Figure 3 output."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel as nib
import nibabel.freesurfer.io as fsio
from nilearn import plotting
from qc.publication_style import PALETTE, set_publication_style

VIEWS = (('lh', 'lateral'), ('lh', 'medial'), ('rh', 'lateral'), ('rh', 'medial'))
CMAP = mpl.colormaps['RdBu_r'].copy()


def render(output, fsaverage, destination):
    output, fsaverage, destination = map(Path, (output, fsaverage, destination))
    destination.mkdir(parents=True, exist_ok=True)
    loadings = pd.read_csv(output / 'tables/figure3B_pca_loadings.csv')
    depth = loadings.normalized_depth.to_numpy()
    set_publication_style()
    fig, ax = plt.subplots(figsize=(5.7, 3.15))
    for index, (color, marker) in enumerate(((PALETTE['blue'], 'o'),
                                              (PALETTE['orange'], 's'))):
        sign = -1 if index == 0 else 1
        ax.plot(depth, sign * loadings[f'PC{index + 1}'], color=color, linestyle='-',
                marker=marker, markevery=4, linewidth=2.6, label=f'PC{index + 1}')
    ax.axhline(0, color='#777777', linewidth=.8)
    ax.plot(depth, np.full(len(depth), 1 / np.sqrt(len(depth))),
            color='#888888', linestyle='--', linewidth=.8,
            label='Overall level (fixed)')
    ax.set(xlim=(0, 1), xlabel='Normalized depth (0 pial → 1 white)',
           ylabel='Loading', title='Main cortical-depth shape components')
    ax.legend(loc='center left', bbox_to_anchor=(1.015, .5), frameon=True,
              facecolor='white', edgecolor='#C7C7C7', framealpha=.97,
              fancybox=False, borderpad=.55, labelspacing=.5,
              handlelength=2.4, handletextpad=.65)
    fig.subplots_adjust(right=.78)
    fig.savefig(destination / 'Figure3B_01_PC1_PC2_loadings.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    cached_overall = destination / 'Figure3B_overall_level_mean.npy'
    if cached_overall.is_file():
        overall = np.load(cached_overall)
    else:
        raw = np.load(output / 'cache/raw_md.npy', mmap_mode='r')
        mask = np.load(output / 'tables/figure3_analysis_mask.npy').reshape(-1).astype(bool)
        n, vertices, depths = raw.shape
        assert depths == len(depth) and vertices == len(mask)
        total = np.zeros(vertices); counts = np.zeros(vertices, dtype=np.int32)
        for subject in raw:
            mean = np.asarray(subject.mean(axis=1), float)
            good = mask & np.isfinite(mean)
            total[good] += mean[good]; counts[good] += 1
        overall = np.divide(total, counts, out=np.full(vertices, np.nan), where=counts > 0)
        np.save(cached_overall, overall)
    vertices = len(overall)
    half = vertices // 2
    cortical_mean = np.nanmean(overall)
    maps = {'Overall level': {h: (overall - cortical_mean)[i*half:(i+1)*half]
                              for i, h in enumerate(('lh', 'rh'))}}
    for pc in ('PC1', 'PC2'):
        maps[pc] = {}
        component_maps = maps[pc]
        for h in ('lh', 'rh'):
            values = np.asarray(nib.load(output / 'surface_maps' / f'{h}.figure3_{pc}_raw_fixed_mean.mgh').get_fdata()).ravel()
            component_maps[h] = -values if pc == 'PC1' else values
        component_mean = np.nanmean(np.concatenate([component_maps[h] for h in ('lh', 'rh')]))
        for h in ('lh', 'rh'):
            component_maps[h] = component_maps[h] - component_mean
    # Match Paper 1 Results pcan_surface_rows: 183 mm wide, 82 mm high.
    fig = plt.figure(figsize=(183 / 25.4, 82 / 25.4))
    grid = fig.add_gridspec(3, 5, width_ratios=(1, 1, 1, 1, .05),
                            left=.05, right=.92, top=.95, bottom=.02, wspace=0, hspace=0)
    for i, (label, hemis) in enumerate(maps.items()):
        values = np.concatenate([hemis[h][np.isfinite(hemis[h])] for h in ('lh', 'rh')])
        vmax = np.percentile(np.abs(values), 98) * 1e3
        vmin = -vmax
        cmap = CMAP
        for j, (h, view) in enumerate(VIEWS):
            ax = fig.add_subplot(grid[i, j], projection='3d')
            mesh = fsaverage / 'surf' / f'{h}.inflated'
            sulc = fsio.read_morph_data(fsaverage / 'surf' / f'{h}.sulc')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                plotting.plot_surf_stat_map(str(mesh), np.nan_to_num(hemis[h] * 1e3),
                    hemi='left' if h == 'lh' else 'right', view=view, bg_map=sulc,
                    cmap=cmap, vmin=vmin, vmax=vmax, threshold=1e-12,
                    colorbar=False, axes=ax, figure=fig, engine='matplotlib')
            ax.set_box_aspect(None, zoom=1.45)
            for coll in ax.collections: coll.set_rasterized(True)
            if i == 0:
                ax.text2D(.5, 1, ('Left lateral', 'Left medial', 'Right lateral', 'Right medial')[j],
                          transform=ax.transAxes, ha='center', fontsize=6)
            if j == 0:
                ax.text2D(-.08, .5, label, transform=ax.transAxes, rotation=90,
                          va='center', ha='center', fontsize=6)
        cax = fig.add_subplot(grid[i, 4]); pos = cax.get_position()
        cax.set_position([pos.x0, pos.y0 + pos.height*.15, pos.width, pos.height*.7])
        cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap,
            norm=mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax), extend='both')
        cb.set_label('Relative to cortical mean (×10⁻³ mm²/s)', fontsize=6)
        cb.ax.tick_params(labelsize=6, width=.5, length=2)
        cb.outline.set_linewidth(.5)
    fig.savefig(destination / 'Figure3B_03_overall_PC1_PC2_group_score_maps.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return destination
