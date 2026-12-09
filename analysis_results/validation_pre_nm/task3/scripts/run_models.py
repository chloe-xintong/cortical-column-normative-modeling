"""Tasks 3.1/3.2/3.3, all trained anew under the PRE-NM configuration."""
import argparse,json,warnings,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from pre_common import *


def representation_kernels(column,regional,cov,train):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        raw={'R-reg-mean':np.nanmean(regional,axis=2),'R-reg-prof':regional.reshape(len(regional),-1),
             'R-col-mean':np.nanmean(column,axis=2),
             'R-contrast':column[...,4:8].mean(-1)-column[...,13:17].mean(-1)}
    kernels={}
    for name,x in raw.items():
        z=transform(x,cov,train);kernels[name]=z@z.T
    z=transform(column,cov,train);flat=z.reshape(len(z),-1);kernels['R-col-full']=flat@flat.T
    training=z[train].reshape(-1,21);values,basis=eigh(training.T@training/len(training))
    values,basis=values[::-1],basis[:,::-1]
    assert np.max(abs(basis.T@basis-np.eye(21)))<1e-8
    fraction=np.cumsum(np.maximum(values,0))/np.maximum(values,0).sum()
    scores=z@basis[:,:4];accumulated=np.zeros((len(z),len(z)))
    for k in range(1,5):
        accumulated=accumulated+scores[:,:,k-1]@scores[:,:,k-1].T
        kernels[f'R-col-pca-{k}']=accumulated.copy()
    kernels['R-col-pca-full']=kernels['R-col-full']
    return {name:kernels[name] for name in NAMES},fraction


def run(stage,task):
    start=time.time()
    mode='addback' if stage=='addback' else 'main';c=cohort(mode)
    if stage in ['representations','addback']:
        repeat=task;trans='log';label='all_representations'
        source=np.load(SOURCE/'ico4_log.npy',mmap_mode='r')
        column=np.asarray(source[c.source_row_index]).reshape(len(c),-1,21)
        regional=np.load(SOURCE/'DK_log.npy',mmap_mode='r')[c.source_row_index].reshape(len(c),68,21)
        kernel=lambda cov,tr:representation_kernels(column,regional,cov,tr)
        paths=[SOURCE/'ico4_log.npy',SOURCE/'DK_log.npy']
    elif stage=='spatial':
        repeat=task%20;label=SCALES[(task%160)//20];trans=['log','raw'][task//160]
        x,path=matrix(c,label,trans);paths=[path]
        kernel=lambda cov,tr:({label:streaming_kernel(x,cov,tr)},np.array([]))
    elif stage=='patch':
        repeat=task;label='patch';trans='log';x,path=matrix(c,label,trans);paths=[path]
        kernel=lambda cov,tr:({'patch':streaming_kernel(x,cov,tr)},np.array([]))
    else:raise ValueError(stage)
    out=ROOT/stage/trans/label/f'repeat_{repeat:02d}'
    if (out/'run_metadata.json').exists():
        old=json.loads((out/'run_metadata.json').read_text())
        if old['status']=='complete' and old['config_hash']==digest(CONFIG):print('already complete',out);return
        raise RuntimeError('Configuration mismatch')
    out.mkdir(parents=True,exist_ok=True)
    analyses=['primary','thickness_adjusted']+(['protocol_sensitivity'] if stage!='addback' else [])
    frames=[];curves=[];logs=[];gates=[]
    for analysis in analyses:
        frame,curve,log,gate=fit_kernel_set(c,repeat,analysis,kernel)
        frames.append(frame.assign(transform=trans,cohort_mode=mode));curves.append(curve)
        logs.extend([dict(analysis=analysis,**v) for v in log]);gates.append(gate)
    d=pd.concat(frames,ignore_index=True)
    assert not d.duplicated(['analysis','representation','subject_id']).any()
    assert d.groupby(['analysis','representation']).size().eq(len(c)).all()
    if stage in ['representations','addback']:
        wide=d.pivot(index=['analysis','subject_id'],columns='representation',values='prediction')
        error=float(abs(wide['R-col-full']-wide['R-col-pca-full']).max());assert error<1e-10
    else:error=None
    d.to_csv(out/'oof_predictions.csv',index=False)
    pd.concat(curves,ignore_index=True).to_csv(out/'inner_alpha_curves.csv',index=False)
    pd.concat(gates,ignore_index=True).to_csv(out/'pca_variance_all_folds.csv',index=False)
    (out/'splits.json').write_text(json.dumps(logs)+'\n')
    c.to_csv(out/'cohort.csv',index=False)
    m=metadata(len(c),stage=stage,repeat=repeat,transform=trans,cohort_mode=mode,PCA_full_identity_error=error,
        source_code_sha256={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('pre_common.py')]},
        feature_paths=[str(p) for p in paths],demographics_sha256=digest(VAL/'task1/demographics.csv'),elapsed_seconds=time.time()-start)
    (out/'run_metadata.json').write_text(json.dumps(m,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['representations','spatial','patch','addback'],required=True);p.add_argument('--task',type=int,required=True);a=p.parse_args();run(a.stage,a.task)
