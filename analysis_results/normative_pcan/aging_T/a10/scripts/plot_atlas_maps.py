"""Render the three frozen A10 atlas maps on left fsaverage inflated surface."""
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
from scipy.spatial import cKDTree
from nilearn import plotting

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_economo_surface import full_map  # noqa: E402

SRC = HERE / 'source'
FS = Path('/home/apps/freesurfer/subjects/fsaverage')
FS6 = Path('/home/apps/freesurfer/subjects/fsaverage6')


def main():
    econ = np.loadtxt(SRC / 'economo_koskinas_fsa5.csv', delimiter=',').astype(int)[:10242]
    ev = full_map('lh', econ)
    mes = np.loadtxt(SRC / 'mesulam_conte69.csv', delimiter=',').astype(int)[:32492]
    sph = nib.load(SRC / 'tpl-fsLR_space-fsaverage_den-32k_hemi-L_sphere.surf.gii').agg_data('pointset')
    full, _ = fs.read_geometry(str(FS / 'surf/lh.sphere.reg'))
    u = lambda x: x / np.linalg.norm(x, axis=1)[:, None]
    _, ix = cKDTree(u(sph)).query(u(full))
    mv = mes[ix]
    layers = np.column_stack([nib.load(SRC / f'tpl-fsaverage_hemi-L_den-164k_desc-layer{k}.shape.gii').agg_data()
                              for k in range(1,7)])
    total = layers.sum(1)
    iv = np.divide(layers[:,3],total,out=np.full(len(total),np.nan),where=total>0)
    n = 40962
    cortex = np.zeros(n,bool);cortex[fs.read_label(str(FS6 / 'label/lh.cortex.label'))]=True
    sulc = fs.read_morph_data(str(FS / 'surf/lh.sulc'))[:n]
    maps = [ev[:n].astype(float),mv[:n].astype(float),iv[:n].astype(float)]
    for a in maps:a[~cortex]=np.nan
    cmap_e=mpl.colors.ListedColormap(['#7B3294','#2474A6','#3A9D48','#E38C31','#F0D420'])
    cmap_m=mpl.colors.ListedColormap(['#B35875','#E69F00','#56B4E9','#0072B2'])
    cmap_i=mpl.colormaps['viridis']
    mpl.rcParams.update({'font.family':'sans-serif','font.size':7,'pdf.fonttype':42,'ps.fonttype':42})
    fig=plt.figure(figsize=(183/25.4,125/25.4))
    gs=fig.add_gridspec(3,2,left=.11,right=.82,top=.95,bottom=.05,wspace=0,hspace=0)
    labels=['von Economo types','Mesulam levels','BigBrain layer-IV share']
    for row,(values,cmap,vmin,vmax) in enumerate([(maps[0],cmap_e,1,5),(maps[1],cmap_m,1,4),(maps[2],cmap_i,0,.3)]):
        for col,view in enumerate(('lateral','medial')):
            ax=fig.add_subplot(gs[row,col],projection='3d')
            plotting.plot_surf_stat_map(str(FS6 / 'surf/lh.inflated'),values,
                                        hemi='left',view=view,bg_map=sulc,bg_on_data=True,darkness=.65,
                                        cmap=cmap,vmin=vmin,vmax=vmax,colorbar=False,axes=ax,figure=fig,
                                        engine='matplotlib')
            ax.set_box_aspect(None,zoom=1.45)
            if row==0:ax.set_title('Left '+view,fontsize=7)
            if col==0:ax.text2D(-.04,.5,labels[row],rotation=90,va='center',ha='center',fontsize=7,transform=ax.transAxes)
    for row, (names, colors) in enumerate([
        (['agranular','frontal','parietal','polar','granular'], cmap_e.colors),
        (['paralimbic','heteromodal','unimodal','idiotypic'], cmap_m.colors)]):
        for k, (name, color) in enumerate(zip(names, colors), start=1):
            yy = .76-row*.32-(k-1)*.026
            fig.text(.83, yy, '■', color=color, fontsize=8, va='top')
            fig.text(.85, yy, f'{k} {name}', fontsize=6, va='top')
    cax=fig.add_axes([.86,.09,.015,.20]);cb=mpl.colorbar.ColorbarBase(cax,cmap=cmap_i,norm=mpl.colors.Normalize(0,.3))
    cb.set_label('IV / I–VI',fontsize=6);cb.ax.tick_params(labelsize=6)
    fig.text(.83,.33,'Gray: no data',fontsize=6)
    with plt.rc_context({'savefig.bbox':None}):
        fig.savefig(HERE/'FigS_A10_maps.pdf')
        fig.savefig(HERE/'FigS_A10_maps.png',dpi=300)
    plt.close(fig)


if __name__=='__main__':main()
