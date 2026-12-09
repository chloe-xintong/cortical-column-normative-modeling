"""CN194 log-MD full-column minus depth-mean paired delta-R2 CI."""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, CONFIG, INPUTS, cohort, fit_outer, load_matrix, digest

OUT=ROOT/'outputs/full_vs_column_mean'


def run(repeat):
    started=time.time(); c=cohort(); assert len(c)==194
    assert not set(c.subject_id)&{'D0271','D0285'}
    fullpath=ROOT/f'outputs/models/log/ico4/repeat_{repeat:02d}'
    meta=json.loads((fullpath/'run_metadata.json').read_text())
    assert meta['status']=='complete' and meta['config_sha256']==digest(CONFIG)
    source=load_matrix('ico4','log')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mean=np.nanmean(source.reshape(194,-1,21),axis=2)
    out=OUT/f'repeat_{repeat:02d}';out.mkdir(parents=True,exist_ok=True)
    frames=[];curves=[];split_log=[]
    full_splits=json.loads((fullpath/'splits.json').read_text())
    for i,analysis in enumerate(['primary','thickness_adjusted']):
        for fold in range(5):
            frame,curve,split=fit_outer(mean,c,repeat,fold,analysis)
            assert split==full_splits[i*5+fold]
            frames.append(frame);curves.append(curve);split_log.append(split)
        print(f'repeat={repeat} {analysis} elapsed={time.time()-started:.1f}s',flush=True)
    pd.concat(frames,ignore_index=True).to_csv(out/'oof_predictions.csv',index=False)
    pd.concat(curves,ignore_index=True).to_csv(out/'inner_alpha_curves.csv',index=False)
    (out/'splits.json').write_text(json.dumps(split_log)+'\n')
    (out/'run_metadata.json').write_text(json.dumps({'status':'complete','repeat':repeat,
        'config_sha256':digest(CONFIG),'source_sha256':digest(__file__),
        'feature_rule':'mean(log MD) over all 21 depths per ico4 column, before fold-local imputation/residualization/scaling',
        'source_matrix_sha256':json.loads((INPUTS/'run_metadata.json').read_text())['matrix_sha256']['ico4_log.npy'],
        'source_full_predictions_sha256':digest(fullpath/'oof_predictions.csv'),
        'nested_splits_match_full':True,'elapsed_seconds':time.time()-started},indent=2)+'\n')


def summarize():
    arrays=[];paths=[]
    for repeat in range(20):
        mp=OUT/f'repeat_{repeat:02d}'
        fp=ROOT/f'outputs/models/log/ico4/repeat_{repeat:02d}'
        meta=json.loads((mp/'run_metadata.json').read_text())
        assert meta['status']=='complete' and meta['config_sha256']==digest(CONFIG)
        assert meta['nested_splits_match_full']
        for name,path in [('full',fp/'oof_predictions.csv'),('mean',mp/'oof_predictions.csv')]:
            d=pd.read_csv(path);assert len(d)==388
            arrays.append(d.assign(representation=name));paths.append(path)
    d=pd.concat(arrays,ignore_index=True)
    keys=['analysis','repeat','subject_id']
    assert not d.duplicated(keys+['representation']).any()
    assert len(d)==2*2*20*194
    for col in ['age','outer_fold','baseline_prediction']:
        assert d.groupby(keys)[col].nunique().eq(1).all(),col
    assert not set(d.subject_id)&{'D0271','D0285'}
    d['se']=(d.prediction-d.age)**2
    d['base_se']=(d.baseline_prediction-d.age)**2
    samples=np.random.default_rng(20261202).integers(0,194,size=(10000,194))
    results=[];subjectrows=[];drawrows=[]
    for analysis,g in d.groupby('analysis'):
        s=g.groupby(['subject_id','representation'])[['age','se','base_se']].mean()
        loss=s.se.unstack('representation').sort_index()
        age=s.age.unstack('representation').loc[loss.index,'full'].to_numpy()
        assert len(age)==194
        assert g.groupby(['subject_id','representation']).repeat.nunique().eq(20).all()
        difference=(loss['mean']-loss['full']).to_numpy()
        variance=np.var(age)
        estimate=difference.mean()/variance
        draws=difference[samples].mean(axis=1)/np.var(age[samples],axis=1)
        lower,upper=np.quantile(draws,[.025,.975])
        base=s.base_se.unstack('representation').loc[loss.index,'full']
        full=(base-loss['full']).mean()/variance
        mean=(base-loss['mean']).mean()/variance
        assert np.isclose(estimate,full-mean,atol=1e-14)
        results.append(dict(analysis=analysis,n_subjects=194,repeats=20,
            full_delta_r2=full,column_mean_delta_r2=mean,full_minus_mean_delta_r2=estimate,
            ci95_low=lower,ci95_high=upper,bootstrap_repetitions=10000,bootstrap_seed=20261202))
        subjectrows.append(pd.DataFrame({'analysis':analysis,'subject_id':loss.index,'age':age,
            'full_mean_squared_loss':loss['full'].to_numpy(),'column_mean_squared_loss':loss['mean'].to_numpy(),
            'paired_loss_difference_mean_minus_full':difference}))
        drawrows.append(pd.DataFrame({'analysis':analysis,'bootstrap_draw':np.arange(10000),'full_minus_mean_delta_r2':draws}))
    result=pd.DataFrame(results)
    result.to_csv(OUT/'paired_delta_r2_full_minus_mean.csv',index=False)
    pd.concat(subjectrows).to_csv(OUT/'subject_paired_losses.csv',index=False)
    pd.concat(drawrows).to_csv(OUT/'bootstrap_draws.csv',index=False)
    (OUT/'run_metadata.json').write_text(json.dumps({'status':'complete','config_sha256':digest(CONFIG),
        'source_sha256':digest(__file__),'input_sha256':{str(p):digest(p) for p in paths},
        'n_subjects':194,'repeats':20,'bootstrap_unit':'subject',
        'bootstrap_repetitions':10000,'bootstrap_seed':20261202,
        'ci':'pointwise percentile 95%; no multiplicity adjustment requested',
        'aggregation':'mean squared loss over 20 repeats per subject; common resampled IDs and recalculated age variance',
        'pairing_checks_passed':True,'predictions':'genuinely refitted CN194 models; neither excluded subject used in any fold',
        'retraining_in_bootstrap':False},indent=2)+'\n')
    print(result.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repeat',type=int);p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.summarize:summarize()
    else:
        assert a.repeat is not None and 0<=a.repeat<20
        run(a.repeat)
