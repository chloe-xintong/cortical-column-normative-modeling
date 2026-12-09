"""Descriptive D0165 depth/band and spatial audit; preset tests unchanged."""
import json,warnings,sys
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import map_coordinates
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from nilearn.plotting import plot_surf_stat_map

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'task3/scripts'))
from pre_common import metadata,digest,CFG,CONFIG,REPO
OUT=ROOT/'D0165_followup';OUT.mkdir(exist_ok=True)
SUB=ROOT/'subjects/D0165'
FS=Path('/home/apps/freesurfer/subjects/fsaverage4/surf')
FEATURE=Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs/features')
PROC=Path('/mnt/newStor/paros/paros_WORK/xintong/data/processed/dwi/D0165')


def surface(values,name,labels,limit):
    fig=plt.figure(figsize=(12,2.65*len(labels)))
    nodes=META
    for row,label in enumerate(labels):
        for col,(hemi,view) in enumerate([('lh','lateral'),('lh','medial'),('rh','medial'),('rh','lateral')]):
            mesh=nib.freesurfer.read_geometry(FS/f'{hemi}.inflated')
            bg=nib.freesurfer.read_morph_data(FS/f'{hemi}.sulc')
            select=nodes.hemisphere.eq(hemi).to_numpy()
            v=np.full(len(mesh[0]),np.nan);v[nodes.loc[select,'ico_node_id'].to_numpy(int)]=values[select,row]*1000
            ax=fig.add_subplot(len(labels),4,row*4+col+1,projection='3d')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                plot_surf_stat_map(mesh,v,bg_map=bg,hemi='left' if hemi=='lh' else 'right',view=view,
                    axes=ax,figure=fig,cmap='RdBu_r',vmin=-limit*1000,vmax=limit*1000,
                    colorbar=False,symmetric_cbar=True,title=f'{label} · {hemi} {view}',title_font_size=8)
    fig.subplots_adjust(left=.01,right=.94,bottom=.02,top=.96,wspace=0,hspace=.03)
    cbax=fig.add_axes([.95,.2,.012,.6]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-limit*1000,limit*1000),cmap='RdBu_r'),cax=cbax)
    cb.set_label('New − old MD (10⁻³ mm²/s)\nColor clipped; numeric outputs untruncated',fontsize=8)
    fig.suptitle('D0165 · ico4 nodes · fixed original valid columns · no statistical threshold',fontsize=11)
    fig.savefig(OUT/f'{name}.png',dpi=160);fig.savefig(OUT/f'{name}.pdf');plt.close(fig)


def native_views(old,new,coords,valid):
    a=np.where(valid[:,None],abs(new-old),np.nan)
    node,depth=np.unravel_index(np.nanargmax(a),a.shape)
    voxel=np.rint(coords[node,depth]).astype(int)
    images=[('Old mean b0',PROC/'D0165_corrected_mean_b0.nii.gz'),
            ('New mean b0',SUB/'preprocess/D0165_corrected_mean_b0.nii.gz'),
            ('Old MD',PROC/'D0165_md.nii.gz'),('New MD',SUB/'preprocess/D0165_adc.nii.gz')]
    fig,axes=plt.subplots(4,3,figsize=(10,12))
    for row,(label,path) in enumerate(images):
        im=nib.load(path);data=im.get_fdata();low,high=np.nanpercentile(data[data>0],[2,99])
        for axis in range(3):
            plane=np.take(data,int(np.clip(voxel[axis],0,data.shape[axis]-1)),axis=axis).T
            axes[row,axis].imshow(plane,origin='lower',cmap='gray',vmin=low,vmax=high)
            remains=[v for v in range(3) if v!=axis]
            axes[row,axis].plot(voxel[remains[0]],voxel[remains[1]],'+',color='red',ms=10)
            axes[row,axis].set_title(f'{label} · axis {axis} @ {voxel[axis]}',fontsize=9);axes[row,axis].axis('off')
    fig.suptitle(f'Largest absolute node-depth change: {META.iloc[node].hemisphere} {META.iloc[node].dk_label_name}, depth {depth/20:.2f}\nVoxel-space views on original DWI grid; individual image contrast scales',fontsize=10)
    fig.tight_layout();fig.savefig(OUT/'D0165_native_images_at_peak_change.png',dpi=160);plt.close(fig)
    return node,depth,voxel.tolist()


def main():
    global META
    META=pd.read_csv(FEATURE/'feature_metadata/features_ico4_md.csv').drop_duplicates(['hemisphere','ico_node_id']).reset_index(drop=True)
    olds=[];news=[];valids=[];coordinates=[];inputs=[]
    for hemi in ['lh','rh']:
        p=SUB/f'{hemi}_paired_ico4_profiles.npz';inputs.append(p)
        with np.load(p) as z:
            select=META.hemisphere.eq(hemi)
            np.testing.assert_array_equal(z['fsaverage_vertex_id'],META.loc[select,'fsaverage_vertex_id'])
            olds.append(z['old']);news.append(z['new']);valids.append(z['original_column_valid']);coordinates.append(z['dwi_voxel_coordinates'])
    old,new=np.concatenate(olds),np.concatenate(news);valid=np.concatenate(valids).astype(bool);coords=np.concatenate(coordinates)
    delta=new-old;delta[~valid]=np.nan
    metrics=pd.read_csv(SUB/'paired_depth_metrics.csv');metrics.to_csv(OUT/'D0165_depthwise_metrics.csv',index=False)
    metrics[~metrics.negligible].to_csv(OUT/'D0165_failed_depths.csv',index=False)
    mask=pd.read_csv(REPO/'analysis_results/figure6_modeling/outputs/depth_contrast_r9/node_mask.csv').in_mask.to_numpy(bool)
    assert len(mask)==4687 and mask.sum()==4517
    summaries=[];bands={}
    for name,indices in [('outer_20_35',np.arange(4,8)),('inner_65_80',np.arange(13,17))]:
        bands[name]=(old[:,indices].mean(1),new[:,indices].mean(1))
    bands['contrast_outer_minus_inner']=(bands['outer_20_35'][0]-bands['inner_65_80'][0],bands['outer_20_35'][1]-bands['inner_65_80'][1])
    for name,(a,b) in bands.items():
        META[f'{name}_old']=a;META[f'{name}_new']=b;META[f'{name}_new_minus_old']=np.where(valid,b-a,np.nan)
        for scope,keep0 in [('all4687',valid),('R9_fixed4517',valid&mask)]:
            keep=keep0&np.isfinite(a)&np.isfinite(b);diff=b[keep]-a[keep]
            summaries.append(dict(subject_id='D0165',scope=scope,quantity=name,n_nodes=int(keep.sum()),old_mean=float(a[keep].mean()),new_mean=float(b[keep].mean()),mean_change=float(diff.mean()),median_change=float(np.median(diff)),median_absolute_change=float(np.median(abs(diff))),p95_absolute_change=float(np.quantile(abs(diff),.95)),max_absolute_change=float(abs(diff).max()),nodewise_pearson_r=float(pearsonr(a[keep],b[keep]).statistic)))
    pd.DataFrame(summaries).to_csv(OUT/'D0165_H1_band_and_contrast_changes.csv',index=False)
    # Descriptive localization of large changes, never replacing the original criterion.
    node_rms=np.sqrt(np.nanmean(delta**2,axis=1));META['rms_change_all21']=node_rms;META['original_valid']=valid
    for label,path in [('old',PROC/'D0165_corrected_mean_b0_brain_mask.nii.gz'),('new',SUB/'preprocess/D0165_corrected_mean_b0_brain_mask.nii.gz')]:
        image=nib.load(path);d=image.get_fdata()
        np.testing.assert_allclose(image.affine,nib.load(PROC/'D0165_md.nii.gz').affine,atol=1e-4,rtol=0)
        occupancy=map_coordinates(d,coords.reshape(-1,3).T,order=1,mode='constant',cval=0).reshape(4687,21)
        META[f'{label}_mask_min_occupancy']=occupancy.min(1)
    threshold=float(np.nanquantile(node_rms[valid],.95));top=valid&(node_rms>=threshold)
    regions=META[valid].groupby(['hemisphere','dk_label_name']).agg(n_nodes=('ico_node_id','size'),median_rms=('rms_change_all21','median'),max_rms=('rms_change_all21','max')).reset_index().sort_values('max_rms',ascending=False)
    regions.to_csv(OUT/'D0165_region_change_summary.csv',index=False)
    META.to_csv(OUT/'D0165_node_changes_and_mask_support.csv',index=False)
    pd.DataFrame(dict(subject_id='D0165',hemisphere=np.repeat(META.hemisphere.to_numpy(),21),ico_node_id=np.repeat(META.ico_node_id.to_numpy(),21),depth_index=np.tile(np.arange(21),4687),new_minus_old_MD=delta.ravel())).to_csv(OUT/'D0165_all_node_depth_differences.csv',index=False)
    np.savez_compressed(OUT/'D0165_full_node_depth_data.npz',old=old,new=new,delta=delta,original_valid=valid,dwi_voxel_coordinates=coords)
    localization=[]
    for depth in [7,13,16,20]:
        keep=valid&np.isfinite(old[:,depth])&np.isfinite(new[:,depth]);error=(new[keep,depth]-old[keep,depth])**2
        n=max(1,int(np.ceil(.01*len(error))));energy=float(np.sort(error)[-n:].sum()/error.sum())
        cut=np.quantile(abs(new[keep,depth]-old[keep,depth]),.99);remaining=keep&(abs(new[:,depth]-old[:,depth])<=cut)
        localization.append(dict(depth=depth/20,top1_percent_nodes_fraction_squared_difference=energy,
            r_after_descriptively_omitting_top1_percent_changes=float(pearsonr(old[remaining,depth],new[remaining,depth]).statistic)))
    pd.DataFrame(localization).to_csv(OUT/'D0165_error_concentration_descriptive.csv',index=False)
    limit=float(np.nanquantile(abs(delta[valid]),.99))
    for number,depths in enumerate([range(0,7),range(7,14),range(14,21)],1):
        surface(delta[:,list(depths)],f'D0165_depth_changes_page{number}',[f'depth {v/20:.2f}' for v in depths],limit)
    banddiff=np.column_stack([META[f'{name}_new_minus_old'] for name in bands])
    bandlimit=float(np.nanquantile(abs(banddiff[valid]),.99))
    surface(banddiff,'D0165_H1_band_changes',['Outer 20–35%','Inner 65–80%','H1 outer − inner'],bandlimit)
    peak_node,peak_depth,peak_voxel=native_views(old,new,coords,valid)
    m=metadata(1,n_CN_SD_reference=194,source_sha256=digest(__file__),input_sha256={str(p):digest(p) for p in inputs},
        failed_depths=metrics.loc[~metrics.negligible,'depth_fraction'].tolist(),
        plot_color_limit_abs_MD=limit,plot_clipping_quantile=.99,
        localization_top5_percent_definition='top5% node RMS change across21 depths, exploratory only',
        top5_percent_nodes=int(top.sum()),top5_percent_old_mask_partial_fraction=float((META.loc[top,'old_mask_min_occupancy']<.999).mean()),
        other_nodes_old_mask_partial_fraction=float((META.loc[valid&~top,'old_mask_min_occupancy']<.999).mean()),
        top5_percent_new_mask_partial_fraction=float((META.loc[top,'new_mask_min_occupancy']<.999).mean()),
        peak_node=int(peak_node),peak_depth=int(peak_depth),peak_voxel=peak_voxel,
        interpretation='Descriptive spatial audit only; locations near boundaries do not establish artifacts or physical readout truth. Original thresholds and failed-depth labels unchanged.')
    (OUT/'run_metadata.json').write_text(json.dumps(m,indent=2)+'\n')
    print(pd.DataFrame(summaries).to_string(index=False));print(regions.head(10).to_string(index=False));print(json.dumps(m,indent=2))


if __name__=='__main__':main()
