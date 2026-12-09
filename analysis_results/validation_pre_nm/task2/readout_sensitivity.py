"""PRE-NM task2: readout-only P2 rerun and paired 21-depth MD audit."""
import argparse,json,re,shlex,subprocess,sys,time,os
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'task3/scripts'))
from pre_common import VAL,REPO,SOURCE,CONFIG,CFG,digest,metadata
sys.path.insert(0,str(REPO/'04_profile_sampling'))
from sample_template_columns import sample_columns,load_metric
from transform_t1_columns_to_dwi import load_transform_matrix,load_dwi_geometry
FEATURE=Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs/features')
PROFILES=Path('/mnt/newStor/paros/paros_WORK/xintong/results/fsaverage_result/columns')
PROCESSED=Path('/mnt/newStor/paros/paros_WORK/xintong/data/processed/dwi')


def history(sid):
    path=PROCESSED/sid/f'{sid}_04_preprocessed.mif'
    lines=subprocess.check_output(['mrinfo',str(path),'-property','command_history'],text=True).splitlines()
    line=next(v for v in lines if 'dwifslpreproc' in v.split()[0]);args=shlex.split(re.sub(r'\s+\(version=[^)]*\)\s*$','',line))
    return dict(original_history=line,pe_dir=args[args.index('-pe_dir')+1],old_readout=float(args[args.index('-readout_time')+1]),eddy_options=args[args.index('-eddy_options')+1].strip())


def prepare():
    c=pd.read_csv(VAL/'task1/cohort_imaging_194.csv');assert len(c)==194
    p2=c[c.protocol.eq('P2')].sort_values('subject_id').copy()
    p2['age_tercile']=pd.qcut(p2.age_at_scan,q=3,labels=False)
    rng=np.random.default_rng(CFG['task2']['sample_seed']);chosen=[]
    for tercile,n in enumerate(CFG['task2']['age_tercile_allocation']):
        group=p2[p2.age_tercile.eq(tercile)]
        chosen.extend(rng.choice(group.index.to_numpy(),size=n,replace=False))
    p2=p2.loc[chosen].reset_index(drop=True)
    inv=pd.read_csv(REPO/'data_preparation/data_inventory/adrc_data_inventory_harmonized.csv').set_index('subject')
    rows=[]
    for person in p2.itertuples():
        sid=person.subject_id;h=history(sid);assert h['eddy_options']=='--repol --slm=linear'
        source=inv.loc[sid]
        row=dict(subject_id=sid,age_at_scan=float(person.age_at_scan),age_tercile=int(person.age_tercile),protocol='P2',
                 dwi=str(source.dwi_path),bvec=str(source.bvec_path),bval=str(source.bval_path),reverse_b0=str(source.reverse_b0_path),
                 new_readout=CFG['task2']['new_readout_seconds'],**h)
        for name in ['dwi','bvec','bval','reverse_b0']:assert Path(row[name]).is_file()
        assert np.isclose(row['old_readout'],.076191)
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT/'selected_P2_manifest.csv',index=False)
    orig=pd.read_csv(SOURCE/'cohort.csv');indices=orig.reset_index().set_index('subject_id').loc[c.subject_id,'index'].to_numpy(int)
    x=np.asarray(np.load(SOURCE/'ico4_raw.npy',mmap_mode='r')[indices],float).reshape(194,4687,21)
    sd=np.nanstd(x,axis=0,ddof=1)
    np.save(ROOT/'reference_node_depth_SD_CN194.npy',sd)
    pd.DataFrame(dict(depth_index=np.arange(21),depth_fraction=np.arange(21)/20,
        median_nodewise_between_subject_SD=np.nanmedian(sd,axis=0),
        cortical_mean_between_subject_SD=np.nanstd(np.nanmean(x,axis=1),axis=0,ddof=1))).to_csv(ROOT/'reference_SD_by_depth.csv',index=False)
    m=metadata(194,n_selected=5,selected_ids=[v['subject_id'] for v in rows],source_sha256=digest(__file__),
        reference_definition=CFG['task2']['reference_SD'],status_detail='prepared; individual preprocessing and comparison pending')
    (ROOT/'preparation_metadata.json').write_text(json.dumps(m,indent=2)+'\n')
    print(pd.DataFrame(rows)[['subject_id','age_at_scan','age_tercile','old_readout','new_readout']].to_string(index=False))


def run(index):
    started=time.time();row=pd.read_csv(ROOT/'selected_P2_manifest.csv').iloc[index];sid=row.subject_id
    out=ROOT/'subjects'/sid;out.mkdir(parents=True,exist_ok=True)
    if (out/'run_metadata.json').exists():raise FileExistsError(out/'run_metadata.json')
    assert str(out.resolve()).startswith(str(ROOT.resolve())+'/subjects/')
    pipeline=REPO/'01_preprocessing/dwi/ADRC/preprocess_dwi.sh';process=out/'preprocess'
    command=['bash',str(pipeline),row.dwi,row.bvec,row.bval,row.reverse_b0,str(process),sid,row.pe_dir,str(row.new_readout)]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='4',MRTRIX_NTHREADS='4',ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    env['PATH']='/home/apps/fsl/6.0.7.6/bin:'+env['PATH']
    (out/'preprocess_command.json').write_text(json.dumps(command)+'\n')
    subprocess.run(command,check=True,env=env,cwd=out)
    newmd=process/f'{sid}_adc.nii.gz';oldmd=PROCESSED/sid/f'{sid}_md.nii.gz'
    ref=PROFILES/sid/'registration'/f'{sid}_dwi_masked.nii.gz'
    before=load_metric(oldmd,ref);after=load_metric(newmd,ref)
    transform=load_transform_matrix(PROFILES/sid/'registration'/f'{sid}_DWI2T1.dat');_,tmov=load_dwi_geometry(ref)
    nodes=pd.read_csv(FEATURE/'feature_metadata/features_ico4_md.csv').drop_duplicates(['hemisphere','ico_node_id'])
    oldparts=[];newparts=[];validparts=[];reproduction=[]
    for hemi in ['lh','rh']:
        ids=nodes[nodes.hemisphere.eq(hemi)].fsaverage_vertex_id.to_numpy(int)
        with np.load(PROFILES/sid/'columns'/f'{sid}_{hemi}_columns.npz',allow_pickle=True) as z:
            points=z['column_points'][ids];mapping=z['mapping_valid'][ids].astype(bool)
        old,coords,*_=sample_columns(points,mapping,before,transform,tmov)
        new,newcoords,*_=sample_columns(points,mapping,after,transform,tmov)
        np.testing.assert_allclose(coords,newcoords,rtol=0,atol=0)
        with np.load(PROFILES/sid/'profiles'/f'{sid}_{hemi}_md_profiles.npz') as z:
            stored=z['profiles'][ids];valid=z['column_valid'][ids].astype(bool)&z['in_analysis_mask'][ids].astype(bool)
        finite=valid[:,None]&np.isfinite(stored)&np.isfinite(old)
        assert finite.any()
        relative=float(np.max(abs(old[finite]-stored[finite])/np.maximum(abs(stored[finite]),1e-12)))
        assert relative<1e-6,('original sampler reproduction failed',sid,hemi,relative)
        reproduction.append(relative);oldparts.append(old);newparts.append(new);validparts.append(valid)
        np.savez_compressed(out/f'{hemi}_paired_ico4_profiles.npz',old=old,new=new,fsaverage_vertex_id=ids,original_column_valid=valid,dwi_voxel_coordinates=coords)
    old=np.concatenate(oldparts);new=np.concatenate(newparts);valid=np.concatenate(validparts)
    assert old.shape==(4687,21)
    sd=pd.read_csv(ROOT/'reference_SD_by_depth.csv')
    stats=[]
    for depth in range(21):
        keep=valid&np.isfinite(old[:,depth])&np.isfinite(new[:,depth]);diff=new[keep,depth]-old[keep,depth]
        medabs=float(np.median(abs(diff)));denom=float(sd.median_nodewise_between_subject_SD.iloc[depth])
        correlation=float(pearsonr(old[keep,depth],new[keep,depth]).statistic)
        missing=int(np.sum(valid&~(np.isfinite(old[:,depth])&np.isfinite(new[:,depth]))))
        stats.append(dict(subject_id=sid,n_CN_reference=194,depth_index=depth,depth_fraction=depth/20,n_paired_nodes=int(keep.sum()),
            n_missing_pairs_in_original_valid_nodes=missing,n_nonpositive_new_in_original_valid_nodes=int(np.sum(valid&(new[:,depth]<=0))),
            median_new_minus_old_MD=float(np.median(diff)),median_absolute_MD_difference=medabs,
            p95_absolute_MD_difference=float(np.quantile(abs(diff),.95)),maximum_absolute_MD_difference=float(abs(diff).max()),
            nodewise_pearson_r=correlation,reference_SD=denom,median_absolute_difference_over_SD=medabs/denom,
            negligible=(medabs/denom<CFG['task2']['negligibility_ratio_strict_upper'] and correlation>=CFG['task2']['negligibility_nodewise_pearson_min'] and missing==0)))
    pd.DataFrame(stats).to_csv(out/'paired_depth_metrics.csv',index=False)
    sources=[Path(row[k]) for k in ['dwi','bvec','bval','reverse_b0']]+[pipeline,oldmd,newmd]
    m=metadata(1,subject_id=sid,n_CN_reference=194,old_readout=float(row.old_readout),new_readout=float(row.new_readout),
        command=command,sampler_reproduction_max_relative_error=max(reproduction),
        input_sha256={str(p):digest(p) for p in sources},elapsed_seconds=time.time()-started)
    (out/'run_metadata.json').write_text(json.dumps(m,indent=2)+'\n')


def summarize():
    frames=[];records=[]
    selected=pd.read_csv(ROOT/'selected_P2_manifest.csv')
    for sid in selected.subject_id:
        path=ROOT/'subjects'/sid
        m=json.loads((path/'run_metadata.json').read_text());assert m['config_hash']==digest(CONFIG)
        frames.append(pd.read_csv(path/'paired_depth_metrics.csv'));records.append(m)
    d=pd.concat(frames,ignore_index=True);assert len(d)==105
    d.to_csv(ROOT/'all_subject_depth_metrics.csv',index=False)
    m=metadata(5,n_CN_reference=194,all_depths_negligible=bool(d.negligible.all()),
        failed_subject_depths=int((~d.negligible).sum()),source_sha256=digest(__file__),
        subject_metadata_sha256={s:digest(ROOT/'subjects'/s/'run_metadata.json') for s in selected.subject_id},
        decision='negligible under preset criterion' if d.negligible.all() else 'not negligible under preset criterion; report and await user before any all-P2 reprocessing')
    (ROOT/'run_metadata.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--subject-index',type=int);p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    elif a.summarize:summarize()
    else:run(a.subject_index)
