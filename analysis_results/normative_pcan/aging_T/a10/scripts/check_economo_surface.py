"""Pre-final ENIGMA source code and spatial alignment QC on fsaverage."""
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from nilearn import plotting

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / 'source'
FS = Path('/home/apps/freesurfer/subjects/fsaverage')
FS6 = Path('/home/apps/freesurfer/subjects/fsaverage6')
LABELS = {0: 'unassigned', 1: 'agranular', 2: 'frontal', 3: 'parietal', 4: 'polar', 5: 'granular'}
COLORS = ['#EEEEEE', '#7B3294', '#2474A6', '#3A9D48', '#E38C31', '#F0D420']


def full_map(hemi, src):
    fs5, _ = fs.read_geometry('/home/apps/freesurfer/subjects/fsaverage5/surf/' + hemi + '.sphere.reg')
    full, _ = fs.read_geometry(str(FS / 'surf' / f'{hemi}.sphere.reg'))
    assert np.array_equal(fs5, full[:10242])
    u = lambda x: x / np.linalg.norm(x, axis=1)[:, None]
    _, nearest = cKDTree(u(fs5)).query(u(full))
    assert np.array_equal(nearest[:10242], np.arange(10242))
    return src[nearest]


def main():
    a = np.loadtxt(SRC / 'economo_koskinas_fsa5.csv', delimiter=',').astype(int)
    assert len(a) == 20484 and set(a) == set(range(6))
    rows = []
    data = {}
    for hemi, offset in [('lh', 0), ('rh', 10242)]:
        values = full_map(hemi, a[offset:offset + 10242])
        data[hemi] = values
        reg, _, names = fs.read_annot(str(FS / 'label' / f'{hemi}.aparc.annot'))
        cortex = np.zeros(len(values), bool)
        cortex[fs.read_label(str(FS / 'label' / f'{hemi}.cortex.label'))] = True
        for region in ('precentral', 'postcentral', 'pericalcarine', 'transversetemporal'):
            code = next(i for i, n in enumerate(names) if n.decode() == region)
            sel = (reg == code) & cortex
            counts = {LABELS[k]: int(np.sum(values[sel] == k)) for k in range(6)}
            rows.append(dict(region=f'{hemi}_{region}', n_vertices=int(sel.sum()), **counts,
                             granular_fraction=counts['granular'] / sel.sum()))
    pd.DataFrame(rows).to_csv(HERE / 'economo_full_surface_spotcheck.csv', index=False)
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.size': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    cmap = mpl.colors.ListedColormap(COLORS)
    fig, axs = plt.subplots(1, 4, figsize=(183 / 25.4, 65 / 25.4), subplot_kw={'projection': '3d'})
    for ax, (hemi, view) in zip(axs, [('lh', 'lateral'), ('lh', 'medial'), ('rh', 'lateral'), ('rh', 'medial')]):
        # fsaverage6 uses the nested fsaverage vertex order, reducing rendering cost.
        sphere6, faces6 = fs.read_geometry(str(FS6 / 'surf' / f'{hemi}.inflated'))
        n = len(sphere6)
        stat = data[hemi][:n].astype(float)
        sulc = fs.read_morph_data(str(FS / 'surf' / f'{hemi}.sulc'))[:n]
        cortex = np.zeros(n, bool)
        cortex[fs.read_label(str(FS6 / 'label' / f'{hemi}.cortex.label'))] = True
        stat[~cortex] = 0
        plotting.plot_surf_stat_map(str(FS6 / 'surf' / f'{hemi}.inflated'), stat,
                                    hemi='left' if hemi == 'lh' else 'right', view=view,
                                    bg_map=sulc, bg_on_data=True, darkness=.55,
                                    cmap=cmap, vmin=0, vmax=5,
                                    colorbar=False, axes=ax, figure=fig, engine='matplotlib')
        ax.set_box_aspect(None, zoom=1.45)
        ax.set_title(f'{hemi} {view}', fontsize=7)
    handles = [mpl.patches.Patch(facecolor=COLORS[k], label=f'{k} {LABELS[k]}') for k in range(1, 6)]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=6)
    fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.15, wspace=0)
    fig.savefig(HERE / 'economo_sulc_alignment_qc.png', dpi=300)
    fig.savefig(HERE / 'economo_sulc_alignment_qc.pdf')
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
