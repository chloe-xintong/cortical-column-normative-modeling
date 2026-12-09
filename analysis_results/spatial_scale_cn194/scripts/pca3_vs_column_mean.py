"""CN194 fold-local PCA-3 vs column mean, shared paired subject bootstrap."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from common import ROOT, CONFIG, INPUTS, cohort, covariates, splits, load_matrix, transform, ridge_predictions, digest

OUT=ROOT/'outputs/pca3_vs_column_mean'


def pca3_kernel(column,cov,train):
    z=transform(column,cov,train)
    profiles=z[train].reshape(-1,21)
    eigenvalues,basis=eigh(profiles.T@profiles/len(profiles))
    eigenvalues,basis=eigenvalues[::-1],basis[:,::-1]
    fraction=np.cumsum(np.maximum(eigenvalues,0))/np.maximum(eigenvalues,0).sum()
    assert np.max(abs(basis.T@basis-np.eye(21)))<1e-8
    projected=z@basis[:,:3]
    k=np.zeros((len(column),len(column)))
    for j in range(3):k+=projected[:,:,j]@projected[:,:,j].T
    return k,float(fraction[2])


def run(repeat):
    started=time.time();c=cohort();assert len(c)==194
    column=load_matrix('ico4','log').reshape(194,-1,21)
    y=c.age_at_scan.to_numpy(float);alphas=np.logspace(-6,8,29)
    out=OUT/f'repeat_{repeat:02d}';out.mkdir(parents=True,exist_ok=True)
    frames=[];curves=[];gates=[];splitlog=[]
    reference=ROOT/f'outputs/full_vs_column_mean/repeat_{repeat:02d}'
    meta=json.loads((reference/'run_metadata.json').read_text())
    assert meta['status']=='complete' and meta['config_sha256']==digest(CONFIG)
    expected=json.loads((reference/'splits.json').read_text())
    for a,analysis in enumerate(['primary','thickness_adjusted']):
        cov=covariates(c,analysis)
        for fold in range(5):
            tr,te,inner=splits(c,repeat,fold);loss=np.zeros(len(alphas));passes=[]
            for j,(it,iv) in enumerate(inner):
                k,fraction=pca3_kernel(column,cov,it)
                pred,_=ridge_predictions(k,y,cov,it,iv,alphas)
                loss+=((pred-y[iv,None])**2).sum(axis=0)
                passes.append(fraction>=.95)
                gates.append(dict(analysis=analysis,repeat=repeat,outer_fold=fold,inner_fold=j,variance_fraction=fraction,passed=fraction>=.95))
            best=int(np.argmin(loss));k,fraction=pca3_kernel(column,cov,tr)
            passes.append(fraction>=.95)
            gates.append(dict(analysis=analysis,repeat=repeat,outer_fold=fold,inner_fold=-1,variance_fraction=fraction,passed=fraction>=.95))
            pred,edf=ridge_predictions(k,y,cov,tr,te,[alphas[best]])
            baseline=cov[te]@np.linalg.lstsq(cov[tr],y[tr],rcond=None)[0]
            frames.append(pd.DataFrame(dict(subject_id=c.subject_id.iloc[te].to_numpy(),age=y[te],prediction=pred[:,0],baseline_prediction=baseline,
                repeat=repeat,outer_fold=fold,analysis=analysis,alpha=alphas[best],effective_df=edf[0],variance_gate_passed=all(passes))))
            curves.append(pd.DataFrame(dict(analysis=analysis,repeat=repeat,outer_fold=fold,alpha=alphas,inner_mse=loss/len(tr))))
            record=dict(repeat=repeat,outer_fold=fold,train_ids=c.subject_id.iloc[tr].tolist(),test_ids=c.subject_id.iloc[te].tolist(),
                inner=[dict(train_ids=c.subject_id.iloc[it].tolist(),validation_ids=c.subject_id.iloc[iv].tolist()) for it,iv in inner])
            assert record==expected[a*5+fold];splitlog.append(record)
        print(f'repeat={repeat} {analysis} elapsed={time.time()-started:.1f}s',flush=True)
    pd.concat(frames).to_csv(out/'oof_predictions.csv',index=False)
    pd.concat(curves).to_csv(out/'inner_alpha_curves.csv',index=False)
    pd.DataFrame(gates).to_csv(out/'pca_variance_all_folds.csv',index=False)
    (out/'splits.json').write_text(json.dumps(splitlog)+'\n')
    (out/'run_metadata.json').write_text(json.dumps(dict(status='complete',repeat=repeat,config_sha256=digest(CONFIG),
        source_sha256=digest(__file__),nested_splits_match_column_mean=True,
        source_matrix_sha256=json.loads((INPUTS/'run_metadata.json').read_text())['matrix_sha256']['ico4_log.npy'],
        pca='training-only pooled standardized residual depth profiles; equal subject/node weights; orthonormal PCs; no post-PCA scaling',elapsed_seconds=time.time()-started),indent=2)+'\n')


def summarize():
    frames=[];paths=[];gates=[]
    for repeat in range(20):
        out=OUT/f'repeat_{repeat:02d}'
        meta=json.loads((out/'run_metadata.json').read_text());assert meta['status']=='complete' and meta['config_sha256']==digest(CONFIG)
        assert meta['nested_splits_match_column_mean']
        for name,path in [('pca3',out/'oof_predictions.csv'),('mean',ROOT/f'outputs/full_vs_column_mean/repeat_{repeat:02d}/oof_predictions.csv')]:
            d=pd.read_csv(path);assert len(d)==388
            frames.append(d.assign(representation=name));paths.append(path)
        gates.append(pd.read_csv(out/'pca_variance_all_folds.csv'))
    d=pd.concat(frames,ignore_index=True);gate=pd.concat(gates,ignore_index=True)
    keys=['analysis','repeat','subject_id']
    assert len(d)==2*2*20*194 and not d.duplicated(keys+['representation']).any()
    assert not set(d.subject_id)&{'D0271','D0285'}
    for col in ['age','outer_fold','baseline_prediction']:assert d.groupby(keys)[col].nunique().eq(1).all(),col
    assert d.groupby(['analysis','representation','subject_id']).repeat.nunique().eq(20).all()
    d['se']=(d.prediction-d.age)**2;d['base_se']=(d.baseline_prediction-d.age)**2
    samples=np.random.default_rng(20261202).integers(0,194,size=(10000,194))
    rows=[];subjects=[];drawrows=[]
    for analysis,g in d.groupby('analysis'):
        s=g.groupby(['subject_id','representation'])[['age','se','base_se']].mean()
        loss=s.se.unstack().sort_index();age=s.age.unstack().loc[loss.index,'pca3'].to_numpy()
        assert len(age)==194
        diff=(loss['mean']-loss['pca3']).to_numpy();variance=np.var(age)
        draws=diff[samples].mean(axis=1)/np.var(age[samples],axis=1)
        lo,hi=np.quantile(draws,[.025,.975]);base=s.base_se.unstack().loc[loss.index,'pca3']
        pc=(base-loss.pca3).mean()/variance;mean=(base-loss['mean']).mean()/variance
        assert np.isclose(pc-mean,diff.mean()/variance,atol=1e-14)
        rows.append(dict(analysis=analysis,comparison='PCA3_minus_column_mean',n_subjects=194,repeats=20,
            candidate_delta_r2=pc,column_mean_delta_r2=mean,delta_r2_difference=diff.mean()/variance,
            ci95_low=lo,ci95_high=hi,variance_gate_all_folds=bool(gate[gate.analysis.eq(analysis)].passed.all()),
            bootstrap_repetitions=10000,bootstrap_seed=20261202))
        subjects.append(pd.DataFrame(dict(analysis=analysis,subject_id=loss.index,age=age,pca3_squared_loss=loss.pca3.to_numpy(),column_mean_squared_loss=loss['mean'].to_numpy())))
        drawrows.append(pd.DataFrame(dict(analysis=analysis,bootstrap_draw=np.arange(10000),pca3_minus_mean_delta_r2=draws)))
    result=pd.DataFrame(rows);result.to_csv(OUT/'paired_delta_r2_pca3_minus_mean.csv',index=False)
    pd.concat(subjects).to_csv(OUT/'subject_paired_losses.csv',index=False)
    pd.concat(drawrows).to_csv(OUT/'bootstrap_draws.csv',index=False)
    gate.to_csv(OUT/'pca_variance_all_folds.csv',index=False)
    full=pd.read_csv(ROOT/'outputs/full_vs_column_mean/paired_delta_r2_full_minus_mean.csv')
    full=full.rename(columns={'full_delta_r2':'candidate_delta_r2','full_minus_mean_delta_r2':'delta_r2_difference'}).assign(comparison='full_minus_column_mean',variance_gate_all_folds=True)
    for a in ['primary','thickness_adjusted']:
        assert np.isclose(full[full.analysis.eq(a)].column_mean_delta_r2.iloc[0],result[result.analysis.eq(a)].column_mean_delta_r2.iloc[0],atol=1e-14)
    combined=pd.concat([full,result],ignore_index=True)
    combined.to_csv(OUT/'paired_delta_r2_full_and_pca3_minus_mean.csv',index=False)
    (OUT/'run_metadata.json').write_text(json.dumps(dict(status='complete',config_sha256=digest(CONFIG),source_sha256=digest(__file__),
        input_sha256={str(p):digest(p) for p in paths},n_subjects=194,repeats=20,bootstrap_repetitions=10000,bootstrap_seed=20261202,
        bootstrap_unit='subject',ci='pointwise percentile 95%; no multiplicity adjustment',pairing_checks_passed=True,
        aggregation='mean subject losses across repeats; same resampled IDs and recalculated age variance',retraining_in_bootstrap=False),indent=2)+'\n')
    print(combined.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repeat',type=int);p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.summarize:summarize()
    else:
        assert a.repeat is not None and 0<=a.repeat<20
        run(a.repeat)
