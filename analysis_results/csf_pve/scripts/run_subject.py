"""T1 FAST segmentation and pre-CSF-sampling DWI-mask/MD boundary audit."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
FAST = Path('/home/apps/fsl/6.0.7.6/bin/fast')
FSLDIR = FAST.parent.parent


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def save_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def describe(values):
    v=np.asarray(values);finite=v[np.isfinite(v)]
    return {'n':int(v.size),'n_nonfinite':int((~np.isfinite(v)).sum()),
            'n_zero':int((v==0).sum()),'n_negative':int((v<0).sum()),
            **{k:float(x) if finite.size else None for k,x in zip(['min','p01','median','p99','max'],
                np.quantile(finite,[0,.01,.5,.99,1]) if finite.size else [0]*5)}}


def boundary_audit(row,out):
    md_img=nib.load(row.md_image)
    mask_img=nib.load(row.dwi_brain_mask)
    if md_img.shape!=mask_img.shape or not np.allclose(md_img.affine,mask_img.affine,atol=1e-5):
        raise ValueError('MD/mask geometry mismatch; no implicit resampling allowed')
    md=np.asarray(md_img.dataobj,dtype=np.float32)
    mask=np.asarray(mask_img.dataobj)>0
    structure=generate_binary_structure(3,1)
    rings={'inside_brain':mask,'inner_boundary_6conn':mask&~binary_erosion(mask,structure=structure),
           'outer_boundary_6conn':binary_dilation(mask,structure=structure)&~mask}
    stats=[{'subject_id':row.subject_id,'region':name,**describe(md[region])} for name,region in rings.items()]
    pd.DataFrame(stats).to_csv(out/'md_mask_boundary.csv',index=False)
    depths=[];missing=[];sources=[Path(row.md_image),Path(row.dwi_brain_mask)]
    floatmask=mask.astype(np.float32)
    for hemi in ['lh','rh']:
        raw_path=Path(getattr(row,f'profile_{hemi}'));clean_path=Path(getattr(row,f'clean_profile_{hemi}'))
        if not raw_path.is_file() or not clean_path.is_file():
            missing.append(hemi);continue
        sources.extend([raw_path,clean_path])
        with np.load(raw_path,allow_pickle=False) as z:
            coordinates=z['dwi_voxel_coordinates'].astype(float)
            raw=z['profiles'].astype(float)
            geometry=z['in_analysis_mask'].astype(bool)&z['mapping_valid'].astype(bool)
            fractions=z['depth_fractions'].astype(float)
            direction=str(z['depth_direction'].item())
            if direction!='pial_to_white' or len(fractions)!=21:
                raise ValueError(f'Unrecognized profile depth convention: {direction}')
            if str(z['coordinate_indexing'].item())!='0-based after subtracting 1 from transform output':
                raise ValueError('Unrecognized voxel coordinate indexing')
        with np.load(clean_path,allow_pickle=False) as z:
            clean=z['profiles'].astype(float)
            retained=geometry&z['column_valid'].astype(bool)
        for d,fraction in enumerate(fractions):
            coords=coordinates[geometry,d]
            finite_coords=np.isfinite(coords).all(axis=1)
            in_bounds=finite_coords&((coords>=0)&(coords<=np.asarray(md.shape)-1)).all(axis=1)
            safe=np.where(np.isfinite(coords),coords,0.)
            sampled=map_coordinates(md,safe.T,order=1,mode='nearest',prefilter=False)
            occupancy=map_coordinates(floatmask,safe.T,order=1,mode='constant',cval=0.,prefilter=False)
            nearest=map_coordinates(floatmask,safe.T,order=0,mode='constant',cval=0.,prefilter=False)
            sampled[~in_bounds]=np.nan
            mixed=in_bounds&(occupancy>1e-6)&(occupancy<1-1e-6)
            raw_values,clean_values=raw[geometry,d],clean[geometry,d]
            comparable=in_bounds&np.isfinite(raw_values)&np.isfinite(sampled)
            difference=np.abs(raw_values[comparable]-sampled[comparable])
            values={'subject_id':row.subject_id,'hemisphere':hemi,'depth_index':d,'depth_fraction_pial_to_white':float(fraction),
                    'outer_0_20pct':bool(fraction<=.2+1e-10),'n_analysis_mapping':int(geometry.sum()),
                    'n_retained_columns':int(retained.sum()),'n_coordinate_oob_or_missing':int((~in_bounds).sum()),
                    'n_nearest_outside_dwi_mask':int((in_bounds&(nearest<.5)).sum()),
                    'n_mixed_mask_interpolation_stencil':int(mixed.sum()),
                    'n_interpolation_not_fully_in_mask':int((in_bounds&(occupancy<1-1e-6)).sum()),
                    'n_raw_zero_with_nonfull_mask':int((in_bounds&(raw_values==0)&(occupancy<1-1e-6)).sum()),
                    'n_sampled_md_zero':int((sampled==0).sum()),
                    'raw_vs_replayed_md_max_abs_error':float(difference.max()) if difference.size else None}
            for label,vector in [('raw',raw_values),('clean',clean_values),('retained_raw',raw[retained,d]),('retained_clean',clean[retained,d])]:
                values.update({f'{label}_{k}':v for k,v in describe(vector).items()})
            depths.append(values)
    if depths:
        pd.DataFrame(depths).to_csv(out/'depth_md_mask_audit.csv',index=False)
    result={'status':'complete' if not missing else 'volume_complete_profiles_missing',
            'missing_profile_hemispheres':missing,'n_depth_rows':len(depths),
            'mask_boundary_definition':'one voxel, six-connected; independent of CSF PVE',
            'depth_convention':'index 0 is pial/outer; index 20 is white/inner',
            'profile_population':'analysis-mask and mapping-valid, without excluding invalid/cleaned columns; retained-column subset also reported',
            'input_sha256':{str(p):sha(p) for p in sources},'csf_sampling_performed':False}
    save_json(out/'boundary_metadata.json',result)
    return result


def run_fast(row,out):
    t1_path,mask_path=Path(row.t1_nu),Path(row.t1_brainmask)
    t1_img,mask_img=nib.load(t1_path),nib.load(mask_path)
    if t1_img.shape!=mask_img.shape or not np.allclose(t1_img.affine,mask_img.affine,atol=1e-5):
        raise ValueError('T1/FreeSurfer brainmask geometry mismatch')
    t1=np.asarray(t1_img.dataobj,dtype=np.float32)
    mask=np.asarray(mask_img.dataobj)>0
    brain=np.where(mask&np.isfinite(t1)&(t1>0),t1,0.)
    image=nib.Nifti1Image(brain,t1_img.affine)
    image.set_qform(t1_img.affine,code=1);image.set_sform(t1_img.affine,code=1)
    input_path=out/'T1_nu_brain.nii.gz'
    nib.save(image,input_path)
    prefix=out/row.subject_id
    command=[str(FAST),'-t','1','-n','3','-o',str(prefix),str(input_path)]
    environment=os.environ.copy()
    environment.update(FSLDIR=str(FSLDIR),FSLOUTPUTTYPE='NIFTI_GZ',OMP_NUM_THREADS='1')
    with open(out/'fast.log','w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=environment,check=True)
    sums=np.zeros(brain.shape,dtype=np.float32);pve_stats=[]
    for tissue in range(3):
        path=Path(str(prefix)+f'_pve_{tissue}.nii.gz')
        img=nib.load(path);pve=np.asarray(img.dataobj,dtype=np.float32)
        if img.shape!=brain.shape or not np.allclose(img.affine,image.affine,atol=1e-5):
            raise ValueError('FAST PVE geometry differs from T1 input')
        if not np.isfinite(pve).all() or pve.min() < -1e-5 or pve.max()>1+1e-5:
            raise ValueError('Invalid PVE probabilities')
        sums+=pve
        mass=float(pve.sum(dtype=float))
        if mass<=0:raise ValueError(f'FAST class {tissue} is empty')
        pve_stats.append({'class':tissue,'tissue':['CSF','GM','WM'][tissue],
                          'weighted_t1_mean':float(np.sum(pve*brain,dtype=float)/mass),
                          'pve_mass_voxels':mass,'path':str(path),'sha256':sha(path)})
    means=[v['weighted_t1_mean'] for v in pve_stats]
    result={'status':'complete','command':command,'fsl_dir':str(FSLDIR),
            'fsl_version':(FSLDIR/'etc/fslversion').read_text().strip(),'fast_binary_sha256':sha(FAST),
            'input_sha256':{str(p):sha(p) for p in [t1_path,mask_path,input_path]},'pve_classes':pve_stats,
            't1_class_intensity_order_csf_gm_wm':bool(means[0]<means[1]<means[2]),
            'max_abs_pve_sum_minus_one_in_t1_support':float(np.abs(sums[brain>0]-1).max()),
            'n_pve_nonzero_outside_t1_support':int(((sums>1e-5)&(brain<=0)).sum()),
            't1_extraction':'bias-corrected nu.mgz times FreeSurfer brainmask>0; DWI mask not applied',
            'scope_limit':'PVE is in conformed T1 volume RAS; zero outside T1 extraction is structural, not proof of absent CSF',
            'csf_sampling_performed':False}
    save_json(out/'fast_metadata.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--stage',choices=['audit','fast','all'],default='all')
    args=parser.parse_args()
    manifest=ROOT/'outputs/subject_manifest_327.csv'
    row=pd.read_csv(manifest).iloc[args.index]
    out=ROOT/'outputs/subjects'/row.subject_id;out.mkdir(parents=True,exist_ok=True)
    started=time.time()
    metadata={'subject_id':row.subject_id,'stage':args.stage,'host':socket.gethostname(),
              'started_epoch':started,'python':platform.python_version(),'numpy':np.__version__,'nibabel':nib.__version__,
              'manifest_sha256':sha(manifest),'source_sha256':sha(__file__),
              'git_hash':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
              'fast_binary':str(FAST),'fast_binary_exists':FAST.is_file(),'csf_sampling_performed':False}
    try:
        if args.stage in ['audit','all']:
            metadata['boundary_status']=boundary_audit(row,out)['status'];gc.collect()
        if args.stage in ['fast','all']:
            metadata['fast_status']=run_fast(row,out)['status']
        metadata['status']='complete'
    except Exception as error:
        metadata.update(status='failed',error=repr(error))
        raise
    finally:
        metadata['elapsed_seconds']=time.time()-started
        save_json(out/f'run_metadata_{args.stage}.json',metadata)
        print(json.dumps(metadata),flush=True)


if __name__=='__main__':
    main()
