"""Unthresholded mask-support diagnostics and readable D0165 figures."""
from pathlib import Path
import json,sys,warnings
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from nilearn.plotting import plot_surf_stat_map
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'D0165_followup'
sys.path.insert(0,str(ROOT.parent/'task3/scripts'))
from pre_common import metadata,digest
FS=Path('/home/apps/freesurfer/subjects/fsaverage4/surf')
PROC=Path('/mnt/newStor/paros/paros_WORK/xintong/data/processed/dwi/D0165')


def main():
    nodes=pd.read_csv(OUT/'D0165_node_changes_and_mask_support.csv')
    with np.load(OUT/'D0165_full_node_depth_data.npz') as z:
        old,new,valid,coords=z['old'],z['new'],z['original_valid'],z['dwi_voxel_coordinates']
    common=valid&nodes.old_mask_min_occupancy.ge(.999).to_numpy()&nodes.new_mask_min_occupancy.ge(.999).to_numpy()
    rows=[]
    for depth in range(21):
        err=(new[:,depth]-old[:,depth])**2;positive=valid&(new[:,depth]>0)&np.isfinite(new[:,depth])
        rows.append(dict(depth_index=depth,depth_fraction=depth/20,n_original=int(valid.sum()),n_common_full_mask_support=int(common.sum()),
            n_new_nonpositive=int(np.sum(valid&(new[:,depth]<=0))),r_original_nodes=pearsonr(old[valid,depth],new[valid,depth]).statistic,
            r_common_full_mask_support=pearsonr(old[common,depth],new[common,depth]).statistic,
            r_new_positive_only=pearsonr(old[positive,depth],new[positive,depth]).statistic,
            fraction_squared_difference_outside_common_support=float(err[valid&~common].sum()/err[valid].sum())))
    pd.DataFrame(rows).to_csv(OUT/'D0165_mask_support_sensitivity_descriptive.csv',index=False)
    values=np.column_stack([nodes[f'{name}_new_minus_old'] for name in ['outer_20_35','inner_65_80','contrast_outer_minus_inner']])
    limit=np.nanquantile(abs(values[valid]),.99)*1000
    fig=plt.figure(figsize=(12,8.5))
    for row,label in enumerate(['Outer 20–35%','Inner 65–80%','H1 outer − inner']):
        for col,(hemi,view) in enumerate([('lh','lateral'),('lh','medial'),('rh','medial'),('rh','lateral')]):
            mesh=nib.freesurfer.read_geometry(FS/f'{hemi}.inflated');bg=nib.freesurfer.read_morph_data(FS/f'{hemi}.sulc');sel=nodes.hemisphere.eq(hemi)
            stat=np.full(len(mesh[0]),np.nan);stat[nodes.loc[sel,'ico_node_id'].to_numpy(int)]=values[sel,row]*1000
            ax=fig.add_subplot(3,4,row*4+col+1,projection='3d')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                plot_surf_stat_map(mesh,stat,bg_map=bg,hemi='left' if hemi=='lh' else 'right',view=view,axes=ax,figure=fig,cmap='RdBu_r',vmin=-limit,vmax=limit,colorbar=False,symmetric_cbar=True,title=f'{label}\n{hemi} {view}',title_font_size=8)
    fig.subplots_adjust(left=.01,right=.92,bottom=.02,top=.92,wspace=.03,hspace=.12)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-limit,limit),cmap='RdBu_r'),cax=fig.add_axes([.94,.2,.015,.6]));cb.set_label('New − old MD (10⁻³ mm²/s)\nColor clipped at 99th percentile',fontsize=9)
    fig.suptitle('D0165 · fixed original valid ico4 nodes · no statistical threshold',y=.99,fontsize=11)
    for ext in ['png','pdf']:fig.savefig(OUT/f'D0165_H1_band_changes_readable.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    # Compare actual mask contours at the largest original node-depth difference.
    delta=np.where(valid[:,None],abs(new-old),np.nan);peak,depth=np.unravel_index(np.nanargmax(delta),delta.shape);voxel=np.rint(coords[peak,depth]).astype(int)
    oldmd=nib.load(PROC/'D0165_md.nii.gz').get_fdata();newmd=nib.load(ROOT/'subjects/D0165/preprocess/D0165_adc.nii.gz').get_fdata()
    om=nib.load(PROC/'D0165_corrected_mean_b0_brain_mask.nii.gz').get_fdata();nm=nib.load(ROOT/'subjects/D0165/preprocess/D0165_corrected_mean_b0_brain_mask.nii.gz').get_fdata()
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for row,(label,data) in enumerate([('Old MD',oldmd),('New MD',newmd)]):
        for axis in range(3):
            ax=axes[row,axis];image=np.take(data,voxel[axis],axis=axis).T;ax.imshow(image,origin='lower',cmap='gray',vmin=0,vmax=.002)
            for mask,color in [(om,'cyan'),(nm,'magenta')]:ax.contour(np.take(mask,voxel[axis],axis=axis).T,levels=[.5],colors=[color],linewidths=.7)
            rest=[v for v in range(3) if v!=axis];ax.plot(voxel[rest[0]],voxel[rest[1]],'+',color='red',ms=10);ax.axis('off');ax.set_title(f'{label} · axis {axis}',fontsize=9)
    fig.suptitle(f'Peak change: {nodes.iloc[peak].hemisphere} {nodes.iloc[peak].dk_label_name}, depth {depth/20:.2f}\nCyan=old mask; magenta=new mask; red cross=sampling location',fontsize=11)
    fig.tight_layout(rect=[0,0,1,.91]);fig.savefig(OUT/'D0165_native_MD_mask_contours.png',dpi=170,bbox_inches='tight');plt.close(fig)
    m=metadata(1,source_sha256=digest(__file__),n_original_valid_nodes=int(valid.sum()),n_common_full_support=int(common.sum()),
        descriptive_common_support_min_r=float(pd.DataFrame(rows).r_common_full_mask_support.min()),
        numerical_thresholds_or_original_decisions_changed=False,
        note='Common support defined using mask interpolation occupancy>=0.999 at all21 depths in both processing versions; diagnostic only; original failure label retained.')
    (OUT/'mask_and_figures_metadata.json').write_text(json.dumps(m,indent=2)+'\n')
    print(json.dumps(m,indent=2))


if __name__=='__main__':main()
