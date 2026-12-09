"""Independent direct-SVD reference and completeness/provenance checks."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from prepare_inputs import ROOT,digest
import run_depth2080 as base
from run_plateau_alpha0 import minimum_norm,CONFIG


def svd_reference():
    started=time.time();inputs=ROOT/'outputs/inputs';d=pd.read_csv(inputs/'cohort.csv')
    y=d.age_at_scan.to_numpy(float)
    cov=np.column_stack([np.ones(len(d)),d.SUBJECT_SEX-1,d.protocol_p2,d.coverage_fraction])
    records=json.loads((ROOT/'outputs/ridge_depth2080/splits_repeat_00.json').read_text())
    record=next(s for s in records if s['analysis']=='primary' and s['outer_fold']==0 and s['inner_fold']==-1)
    lookup={s:i for i,s in enumerate(d.subject_id)}
    train=np.array([lookup[s] for s in record['train_ids']]);test=np.array([lookup[s] for s in record['validation_ids']])
    beta=np.linalg.lstsq(cov[train],y[train],rcond=None)[0]
    response=y[train]-cov[train]@beta
    column=base.select_depths(np.load(inputs/'column_log_profiles.npy',mmap_mode='r'))
    regional=base.select_depths(np.load(inputs/'regional_log_profiles.npy',mmap_mode='r'))
    results=[]
    for name,x in [('R-reg-mean',np.nanmean(regional,axis=2)),('R-col-full',column.reshape(len(d),-1)),('R-contrast',base.contrast_features(column))]:
        z=base.transform(x,cov,train)
        coefficients,_,rank,singular=lstsq(z[train],response,cond=1e-12,lapack_driver='gelsd')
        expected=cov[test]@beta+z[test]@coefficients
        observed,info=minimum_norm(z@z.T,y,cov,train,test)
        error=float(abs(expected-observed).max())
        assert error<1e-7,(name,error)
        assert rank==info['rank'],(name,rank,info['rank'])
        assert info['rank_stable_0p1_to_100x']
        results.append({'representation':name,'features':z.shape[1],'direct_svd_rank':rank,
                        'pseudoinverse_rank':info['rank'],'prediction_max_difference_years':error,
                        'direct_svd_condition_threshold':1e-12})
    result={'status':'passed','reference':'scipy.linalg.lstsq(lapack_driver=gelsd), direct residual feature design',
            'comparisons':results,'elapsed_seconds':time.time()-started}
    (ROOT/'outputs/cohort_audit/alpha0_direct_svd_reference.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


def validate_all():
    source=ROOT/'outputs/ridge_plateau_alpha0'
    expected_input=json.loads((ROOT/'outputs/ridge_depth2080/run_metadata_repeat_00.json').read_text())['input_sha256']
    for repeat in range(20):
        meta=json.loads((source/f'run_metadata_repeat_{repeat:02d}.json').read_text())
        assert meta['status']=='complete' and not meta['smoke']
        assert meta['config_sha256']==digest(CONFIG)
        assert meta['source_sha256']==digest(Path(__file__).with_name('run_plateau_alpha0.py'))
        assert meta['preprocessing_source_sha256']==digest(Path(base.__file__))
        assert meta['input_sha256']==expected_input
        assert meta['split_sha256']==digest(ROOT/f'outputs/ridge_depth2080/splits_repeat_{repeat:02d}.json')
        d=pd.read_csv(source/f'oof_repeat_{repeat:02d}.csv')
        assert len(d)==3920 and d.repeat.eq(repeat).all()
        assert not d.duplicated(['analysis','representation','subject_id']).any()
        assert np.isfinite(d[['alpha0_prediction','floor_prediction','selected_prediction','age']]).all().all()
        assert d.reproduction_max_error.max()<1e-7
        old=pd.read_csv(ROOT/f'outputs/ridge_depth2080/oof_repeat_{repeat:02d}.csv')
        merged=d.merge(old[['analysis','representation','subject_id','outer_fold','age']],on=['analysis','representation','subject_id'],validate='one_to_one')
        np.testing.assert_array_equal(merged.outer_fold_x,merged.outer_fold_y)
        np.testing.assert_array_equal(merged.age_x,merged.age_y)
        fit=pd.read_csv(source/f'fit_diagnostics_repeat_{repeat:02d}.csv')
        assert len(fit)==600 and set(fit.inner_fold)=={-1,0,1,2,3,4}
        assert not fit.duplicated(['analysis','outer_fold','inner_fold','representation']).any()
        assert (fit['rank']<=fit.residual_rank_cap).all()
        assert len(pd.read_csv(source/f'inner_pooled_repeat_{repeat:02d}.csv'))==100
        assert len(pd.read_csv(source/f'low_alpha_curves_repeat_{repeat:02d}.csv'))==4800
    result={'status':'passed','repeats':20,'representations':10,'analyses':2,'fit_diagnostic_rows':12000,
            'oof_rows':78400,'inner_pooled_rows':2000,'low_alpha_curve_rows':96000,
            'original_preprocessing_inputs_and_splits_preserved':True}
    (ROOT/'outputs/cohort_audit/output_validation_plateau_alpha0.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--svd-only',action='store_true');parser.add_argument('--all-only',action='store_true');args=parser.parse_args()
    if not args.all_only:svd_reference()
    if not args.svd_only:validate_all()
