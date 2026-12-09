"""Validate the 13-depth identity, contrast definition, OOF splits and fits."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from prepare_inputs import ROOT,digest
from run_depth2080 import NAMES,ALPHAS,select_depths,contrast_features,transform,ridge_predictions


def real_identity():
    source=ROOT/'outputs/inputs'
    d=pd.read_csv(source/'cohort.csv')
    original=np.load(source/'column_log_profiles.npy',mmap_mode='r')
    column=select_depths(original)
    np.testing.assert_allclose(contrast_features(column),
        np.mean(original[...,4:8],axis=-1)-np.mean(original[...,13:17],axis=-1),atol=0,rtol=0,equal_nan=True)
    assert column.shape==(196,4687,13)
    cov=np.column_stack([np.ones(196),d.SUBJECT_SEX-1,d.protocol_p2,d.coverage_fraction])
    train,test=np.arange(156),np.arange(156,196)
    z=transform(column,cov,train);profiles=z[train].reshape(-1,13)
    _,u=eigh(profiles.T@profiles)
    full,pc=z.reshape(196,-1),(z@u).reshape(196,-1)
    a,_=ridge_predictions(full@full.T,d.age_at_scan.to_numpy(),cov,train,test,ALPHAS)
    b,_=ridge_predictions(pc@pc.T,d.age_at_scan.to_numpy(),cov,train,test,ALPHAS)
    error=float(abs(a-b).max());assert error<1e-10
    result={'status':'passed','n_subjects':196,'n_nodes':4687,'n_depths':13,'n_alphas':29,
            'explicit_full_pca_prediction_error':error,'contrast_matches_original_index_definition':True}
    (ROOT/'outputs/cohort_audit/real_data_identity_depth2080.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--real-only',action='store_true');args=parser.parse_args()
    result=real_identity()
    if not args.real_only:
        source=ROOT/'outputs/ridge_depth2080'
        cohort=pd.read_csv(ROOT/'outputs/inputs/cohort.csv').set_index('subject_id')
        people=set(cohort.index)
        for repeat in range(20):
            d=pd.read_csv(source/f'oof_repeat_{repeat:02d}.csv')
            assert len(d)==3920 and d.repeat.eq(repeat).all()
            assert set(d.representation)==set(NAMES)
            assert not d.duplicated(['analysis','representation','subject_id']).any()
            assert np.isfinite(d[['prediction','baseline_prediction','age','alpha']]).all().all()
            np.testing.assert_allclose(d.age,d.subject_id.map(cohort.age_at_scan),atol=1e-12)
            for _,group in d.groupby(['analysis','representation']):
                assert set(group.subject_id)==people and set(group.outer_fold)==set(range(5))
            splits=json.loads((source/f'splits_repeat_{repeat:02d}.json').read_text())
            original=json.loads((ROOT/f'outputs/ridge_expanded/splits_repeat_{repeat:02d}.json').read_text())
            assert splits==original and len(splits)==60
            for s in splits:
                assert not set(s['train_ids'])&set(s['validation_ids'])
            curves=pd.read_csv(source/f'inner_alpha_curves_repeat_{repeat:02d}.csv')
            assert len(curves)==2*5*10*29
            for (analysis,fold,name),c in curves.groupby(['analysis','outer_fold','representation']):
                assert len(c)==29 and c.inner_mse.notna().all()
                np.testing.assert_allclose(c.sort_values('alpha').alpha,ALPHAS,rtol=1e-12,atol=0)
                best=c.loc[c.inner_mse.idxmin(),'alpha']
                chosen=d.loc[d.analysis.eq(analysis)&d.outer_fold.eq(fold)&d.representation.eq(name),'alpha'].unique()
                assert len(chosen)==1 and np.isclose(best,chosen[0],rtol=1e-12,atol=0)
            pc=pd.read_csv(source/f'pca_repeat_{repeat:02d}.csv')
            assert len(pc)==60 and pc.orthogonality_error.max()<1e-8
            assert 'variance_k14' not in pc
            v=pc[[f'variance_k{k}' for k in range(1,14)]].to_numpy()
            assert (np.diff(v,axis=1)>=-1e-12).all()
            np.testing.assert_allclose(v[:,-1],1.,atol=1e-12)
            identity=d.pivot(index=['analysis','subject_id'],columns='representation',values='prediction')
            assert abs(identity['R-col-full']-identity['R-col-pca-full']).max()<1e-10
            assert d.loc[d.representation.eq('R-col-pca-full'),'pca_k'].eq(13).all()
            meta=json.loads((source/f'run_metadata_repeat_{repeat:02d}.json').read_text())
            old=json.loads((ROOT/f'outputs/ridge_expanded/run_metadata_repeat_{repeat:02d}.json').read_text())
            assert meta['status']=='complete' and not meta['smoke']
            assert meta['input_sha256']==old['input_sha256']
            assert meta['depth_indices']==list(range(4,17))
            assert meta['source_sha256']==digest(ROOT/'scripts/run_depth2080.py')
            assert meta['config_sha256']==digest(ROOT/'config_depth2080.json')
        result.update(repeats=20,representations=10,total_oof_predictions=78400,
                      original_splits_and_source_inputs_unchanged=True)
        (ROOT/'outputs/cohort_audit/output_validation_depth2080.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
