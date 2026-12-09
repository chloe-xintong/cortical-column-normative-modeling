"""PRE-NM shared config, age-stratified splits, train-only Ridge and alpha expansion."""
import hashlib,json,subprocess,sys
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT=Path(__file__).resolve().parents[1]
VAL=ROOT.parent
REPO=VAL.parents[1]
sys.path.insert(0,str(VAL))
from cohort_config import read_config,load_cohort,CONFIG
sys.path.append(str(REPO/'analysis_results/representation_step1/scripts'))
from run_analysis import transform,ridge_predictions
CFG=read_config()
SOURCE=REPO/'analysis_results/spatial_scale_unified/outputs/inputs'
SCALES=['DK','Schaefer100','Schaefer200','Schaefer400','ico3','ico4','ico5','fsaverage']
NAMES=['R-reg-mean','R-reg-prof','R-col-mean','R-col-full']+[f'R-col-pca-{k}' for k in range(1,5)]+['R-col-pca-full','R-contrast']


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def metadata(n,**kwargs):
    return dict(status='complete',config_hash=digest(CONFIG),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),timestamp=datetime.now(ZoneInfo('America/New_York')).isoformat(),n_subjects=n,random_seed=CFG['seed'],**kwargs)


def cohort(mode='main'):
    orig=pd.read_csv(SOURCE/'cohort.csv')
    c=load_cohort(True)
    if mode=='addback':
        extra=orig[orig.subject_id.isin(CFG['addback_sensitivity']['include'])].copy()
        extra['sex_code']=extra.SUBJECT_SEX
        assert extra.sex_code.isin([1,2]).all()
        extra['sex_binary']=extra.sex_code-1
        c=pd.concat([c,extra],ignore_index=True)
    elif mode!='main':raise ValueError(mode)
    c=c.set_index('subject_id').loc[orig[orig.subject_id.isin(c.subject_id)].subject_id].reset_index()
    c['source_row_index']=orig.reset_index().set_index('subject_id').loc[c.subject_id,'index'].to_numpy(int)
    assert c.sex_binary.isin([0.,1.]).all()
    if len(load_cohort())==193:assert 'D0343' not in set(c.subject_id)
    if mode=='main':assert not set(c.subject_id)&{'D0271','D0285'}
    return c


def covariates(c,analysis):
    cov=np.column_stack([np.ones(len(c)),c.sex_binary,c.coverage_fraction])
    if analysis=='thickness_adjusted':cov=np.column_stack([cov,c.global_mean_thickness])
    elif analysis=='protocol_sensitivity':cov=np.column_stack([cov,pd.get_dummies(c.protocol,drop_first=True,dtype=float)])
    elif analysis!='primary':raise ValueError(analysis)
    return cov


def age_bins(age):
    for n in range(5,1,-1):
        bins=np.asarray(pd.qcut(age,q=n,labels=False,duplicates='drop'))
        if len(np.unique(bins))>=2 and pd.Series(bins).value_counts().min()>=5:return bins
    raise ValueError('Not enough subjects in age strata')


def splits(c,repeat,fold):
    cfg=CFG['cv'];seed=CFG['seed'];y=c.age_at_scan.to_numpy(float)
    tr,te=list(StratifiedKFold(cfg['outer_folds'],shuffle=True,random_state=seed+repeat).split(y,age_bins(y)))[fold]
    inner=[(tr[a],tr[b]) for a,b in StratifiedKFold(cfg['inner_folds'],shuffle=True,random_state=seed+101*repeat+fold+1).split(tr,age_bins(y[tr]))]
    return tr,te,inner


def split_record(c,repeat,fold,tr,te,inner):
    return dict(repeat=repeat,outer_fold=fold,train_ids=c.subject_id.iloc[tr].tolist(),test_ids=c.subject_id.iloc[te].tolist(),inner=[dict(train_ids=c.subject_id.iloc[a].tolist(),validation_ids=c.subject_id.iloc[b].tolist()) for a,b in inner])


def select_alpha(loss_fn):
    cfg=CFG['alpha'];grid=np.logspace(cfg['initial_log10_min'],cfg['initial_log10_max'],cfg['initial_count'])
    history=[]
    for extension in range(cfg['maximum_expansions']+1):
        loss=np.asarray(loss_fn(grid));assert np.isfinite(loss).all()
        best=int(np.argmin(loss));history.extend([dict(extension=extension,alpha=float(a),inner_mse=float(v)) for a,v in zip(grid,loss)])
        if extension==cfg['maximum_expansions'] or 0<best<len(grid)-1:
            return float(grid[best]),extension,best in [0,len(grid)-1],history
        lg=np.log10(grid);step=cfg['preserve_grid_spacing_log10'];n=int(round(cfg['expansion_step_log10']/step))
        new=lg[0]-step*np.arange(n,0,-1) if best==0 else lg[-1]+step*np.arange(1,n+1)
        grid=np.power(10,np.sort(np.r_[lg,new]))


class Rows:
    def __init__(self,path,rows):
        self.x=np.load(path,mmap_mode='r');self.rows=np.asarray(rows);self.shape=(len(rows),self.x.shape[1])
    def __len__(self):return len(self.rows)
    def __getitem__(self,key):
        a,b=key
        return self.x[self.rows[a,None],np.asarray(b)[None,:]]


def matrix(c,scale,trans):
    if scale=='patch':path=REPO/'analysis_results/exploratory_ico4_patch/features/X_ico4_patchmean_log.npy'
    else:path=SOURCE/f'{scale}_{trans}.npy'
    return Rows(path,c.source_row_index),path


def streaming_kernel(x,cov,train,chunk=32768):
    k=np.zeros((len(x),len(x)));proj=np.linalg.lstsq(cov[train],np.eye(len(train)),rcond=None)[0]
    for start in range(0,x.shape[1],chunk):
        a=np.asarray(x[:,np.arange(start,min(start+chunk,x.shape[1]))],dtype=float)
        obs=np.isfinite(a[train]);count=obs.sum(0)
        mean=np.divide(np.where(obs,a[train],0).sum(0),count,out=np.zeros(a.shape[1]),where=count>0)
        filled=np.where(np.isfinite(a),a,mean);residual=filled-cov@(proj@filled[train])
        center=residual[train].mean(0);sd=residual[train].std(0);sd[sd<1e-12]=1
        z=(residual-center)/sd;k+=z@z.T
    return k


def fit_kernel_set(c,repeat,analysis,kernel_fn):
    y=c.age_at_scan.to_numpy(float);cov=covariates(c,analysis)
    rows=[];curves=[];logs=[];gate_rows=[]
    for fold in range(CFG['cv']['outer_folds']):
        tr,te,inner=splits(c,repeat,fold)
        ik=[];fractions=[]
        for j,(it,iv) in enumerate(inner):
            matrices,f=kernel_fn(cov,it);ik.append(matrices);fractions.append(f)
            gate_rows.append(dict(analysis=analysis,repeat=repeat,outer_fold=fold,inner_fold=j,**{f'variance_k{k}':float(f[k-1]) for k in range(1,len(f)+1)}))
        outer,f=kernel_fn(cov,tr);fractions.append(f)
        gate_rows.append(dict(analysis=analysis,repeat=repeat,outer_fold=fold,inner_fold=-1,**{f'variance_k{k}':float(f[k-1]) for k in range(1,len(f)+1)}))
        baseline=cov[te]@np.linalg.lstsq(cov[tr],y[tr],rcond=None)[0]
        cache={}
        for name in outer:
            if name=='R-col-pca-full':
                alpha,ext,boundary,pred,edf=cache['R-col-full']
            else:
                def losses(grid):
                    total=np.zeros(len(grid))
                    for (it,iv),mat in zip(inner,ik):
                        pred,_=ridge_predictions(mat[name],y,cov,it,iv,grid);total+=((pred-y[iv,None])**2).sum(0)
                    return total/len(tr)
                alpha,ext,boundary,history=select_alpha(losses)
                pred,df=ridge_predictions(outer[name],y,cov,tr,te,[alpha]);pred=pred[:,0];edf=float(df[0])
                cache[name]=(alpha,ext,boundary,pred,edf)
                curves.extend([dict(analysis=analysis,repeat=repeat,outer_fold=fold,representation=name,**v) for v in history])
            eligible=True
            if name.startswith('R-col-pca-') and name[-1].isdigit():eligible=all(q[int(name[-1])-1]>=CFG['inference']['pca_variance_gate'] for q in fractions)
            rows.append(pd.DataFrame(dict(analysis=analysis,repeat=repeat,outer_fold=fold,subject_id=c.subject_id.iloc[te].to_numpy(),age=y[te],representation=name,prediction=pred,baseline_prediction=baseline,alpha=alpha,n_extensions=ext,alpha_at_final_boundary=boundary,effective_df=edf,variance_gate_passed=eligible)))
        logs.append(split_record(c,repeat,fold,tr,te,inner))
        print(f'repeat={repeat} {analysis} fold={fold}',flush=True)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(curves),logs,pd.DataFrame(gate_rows)
