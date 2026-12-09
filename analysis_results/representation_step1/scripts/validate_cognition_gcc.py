"""GCC target/visit integrity, fold isolation, covariates, and model checks."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from prepare_inputs import ROOT,digest
import run_cognition_gcc as model


def covariates(cohort,analysis):
    cov=np.column_stack([np.ones(len(cohort)),cohort.age_at_scan,cohort.SUBJECT_SEX-1,
                         cohort.protocol_p2,cohort.coverage_fraction])
    if analysis=='primary':cov=np.column_stack([cov,cohort.global_mean_thickness])
    return cov


def real_reference():
    inputs=ROOT/'outputs/inputs';cohort=pd.read_csv(ROOT/'outputs/cognition_inputs/cohort_gcc.csv')
    x=np.load(inputs/'column_log_profiles.npy',mmap_mode='r');regional=np.load(inputs/'regional_log_profiles.npy',mmap_mode='r')
    assert x.shape==(196,4687,21) and regional.shape==(196,68,21)
    cov=covariates(cohort,'primary');train,test=np.arange(156),np.arange(156,196)
    z=model.transform(x,cov,train);profiles=z[train].reshape(-1,21)
    _,basis=eigh(profiles.T@profiles)
    f=z.reshape(196,-1);g=(z@basis).reshape(196,-1)
    first,_=model.ridge_predictions(f@f.T,cohort.global_cognition.to_numpy(),cov,train,test,model.ALPHAS)
    second,_=model.ridge_predictions(g@g.T,cohort.global_cognition.to_numpy(),cov,train,test,model.ALPHAS)
    error=float(abs(first-second).max());assert error<1e-10
    values,_,_=model.kernels(x,regional,cov,train)
    expected=model.transform(np.mean(x[...,4:8],axis=-1)-np.mean(x[...,13:17],axis=-1),cov,train)
    np.testing.assert_allclose(values['R-contrast'],expected@expected.T,atol=1e-10,rtol=0)
    result={'status':'passed','outcome':'GCC','n_depths':21,'contrast_depth_blocks':[[4,5,6,7],[13,14,15,16]],
            'primary_covariates':['intercept','age','sex','protocol','coverage','global_thickness'],
            'full_pca_explicit_prediction_error':error,'contrast_kernel_matches_requested_definition':True}
    (ROOT/'outputs/cohort_audit/real_data_identity_cognition_gcc.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


def validate_all(smoke=False):
    source=ROOT/('outputs/smoke_cognition_gcc' if smoke else 'outputs/ridge_cognition_gcc')
    cohort=pd.read_csv(ROOT/'outputs/cognition_inputs/cohort_gcc.csv');indexed=cohort.set_index('subject_id')
    lookup={sid:i for i,sid in enumerate(cohort.subject_id)}
    assert len(cohort)==196 and cohort.PTID_clean.is_unique and np.isfinite(cohort.global_cognition).all()
    np.testing.assert_allclose(cohort.global_cognition,cohort.Global_Cognition_Composite)
    for repeat in range(1 if smoke else 20):
        d=pd.read_csv(source/f'oof_repeat_{repeat:02d}.csv')
        assert len(d)==3920 and d.repeat.eq(repeat).all()
        assert not d.duplicated(['analysis','representation','subject_id']).any()
        assert set(d.analysis)=={'primary','without_thickness'} and set(d.representation)==set(model.NAMES)
        assert np.isfinite(d[['outcome','prediction','baseline_prediction']]).all().all()
        np.testing.assert_allclose(d.outcome,d.subject_id.map(indexed.global_cognition),atol=1e-12)
        np.testing.assert_allclose(d.age_at_scan,d.subject_id.map(indexed.age_at_scan),atol=1e-12)
        splits=json.loads((source/f'splits_repeat_{repeat:02d}.json').read_text())
        original=json.loads((ROOT/f'outputs/ridge_expanded/splits_repeat_{repeat:02d}.json').read_text())
        for item in original:
            if item['analysis']=='thickness_adjusted':item['analysis']='without_thickness'
        assert splits==original and len(splits)==60
        for record in splits:
            assert not set(record['train_ids'])&set(record['validation_ids'])
            if record['inner_fold']!=-1:continue
            tr=np.array([lookup[s] for s in record['train_ids']]);te=np.array([lookup[s] for s in record['validation_ids']])
            cov=covariates(cohort,record['analysis'])
            beta=np.linalg.lstsq(cov[tr],cohort.global_cognition.to_numpy()[tr],rcond=None)[0]
            rows=d[d.analysis.eq(record['analysis'])&d.outer_fold.eq(record['outer_fold'])&d.representation.eq('R-reg-mean')]
            rows=rows.set_index('subject_id').loc[cohort.subject_id.iloc[te]]
            np.testing.assert_allclose(rows.baseline_prediction,cov[te]@beta,atol=1e-12)
        for _,g in d.groupby(['analysis','representation']):assert set(g.subject_id)==set(cohort.subject_id)
        curves=pd.read_csv(source/f'inner_alpha_curves_repeat_{repeat:02d}.csv');assert len(curves)==2900
        for (analysis,fold,name),c in curves.groupby(['analysis','outer_fold','representation']):
            assert len(c)==29 and c.inner_mse.notna().all()
            selected=c.loc[c.inner_mse.idxmin(),'alpha']
            actual=d.loc[d.analysis.eq(analysis)&d.outer_fold.eq(fold)&d.representation.eq(name),'alpha'].unique()
            assert len(actual)==1 and np.isclose(selected,actual[0],atol=0,rtol=1e-12)
        pca=pd.read_csv(source/f'pca_repeat_{repeat:02d}.csv');assert len(pca)==60
        assert pca.orthogonality_error.max()<1e-8
        np.testing.assert_allclose(pca.variance_k21,1.,atol=1e-12)
        same=d.pivot(index=['analysis','subject_id'],columns='representation',values='prediction')
        assert abs(same['R-col-full']-same['R-col-pca-full']).max()<1e-10
        meta=json.loads((source/f'run_metadata_repeat_{repeat:02d}.json').read_text())
        assert meta['smoke']==smoke and meta['source_sha256']==digest(ROOT/'scripts/run_cognition_gcc.py')
        assert meta['feature_source_sha256']==digest(ROOT/'scripts/run_analysis.py')
        assert meta['config_sha256']==digest(ROOT/'config_cognition_gcc.json')
        assert meta['cohort_sha256']==digest(ROOT/'outputs/cognition_inputs/cohort_gcc.csv')
    result={'status':'passed','smoke':smoke,'n_subjects':196,'outcome':'GCC','repeats':1 if smoke else 20,
            'OOF_predictions':3920 if smoke else 78400,'same_subject_splits_as_age':True,
            'independent_covariate_baselines_verified':True,'no_missing_or_imputed_outcomes':True}
    filename='output_validation_cognition_gcc_smoke.json' if smoke else 'output_validation_cognition_gcc.json'
    (ROOT/'outputs/cohort_audit'/filename).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--reference-only',action='store_true');args=parser.parse_args()
    if args.reference_only:real_reference()
    else:validate_all(args.smoke)
