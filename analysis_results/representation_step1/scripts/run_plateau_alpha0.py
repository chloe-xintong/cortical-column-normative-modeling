"""All-fold low-alpha audit and fixed minimum-norm alpha=0 control.

Zero uses a thresholded Moore-Penrose inverse in the nuisance-orthogonal
training subspace, never division by zero in the positive-alpha routine.
"""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import eigh, null_space

from prepare_inputs import ROOT,digest
import run_depth2080 as base

CONFIG=ROOT/'config_plateau_alpha0.json'
LOW_ALPHAS=np.logspace(-6,-3,7)


def minimum_norm(kernel,y,cov,train,test):
    beta=np.linalg.lstsq(cov[train],y[train],rcond=None)[0]
    residual=y[train]-cov[train]@beta
    complement=null_space(cov[train].T)
    gram=kernel[np.ix_(train,train)]
    reduced=complement.T@gram@complement
    reduced=(reduced+reduced.T)/2
    values,vectors=eigh(reduced)
    largest=max(float(values[-1]),0.)
    rtol=len(train)*np.finfo(float).eps
    tolerance=rtol*largest
    keep=values>tolerance
    rank=int(keep.sum())
    directions=complement@vectors[:,keep]
    if rank:
        dual=directions@((directions.T@residual)/values[keep])
    else:
        dual=np.zeros(len(train))
    prediction=cov[test]@beta+kernel[np.ix_(test,train)]@dual
    train_prediction=cov[train]@beta+gram@dual
    ranks=[int((values>tolerance*f).sum()) for f in [.1,1.,10.,100.]]
    info={'rank':rank,'residual_rank_cap':complement.shape[1],
          'covariate_rank':len(train)-complement.shape[1],
          'pinv_rtol':rtol,'pinv_eigenvalue_cutoff':tolerance,
          'largest_eigenvalue':largest,
          'smallest_kept_eigenvalue':float(values[keep][0]) if rank else 0.,
          'most_negative_eigenvalue':float(min(values[0],0.)),
          'rank_at_cutoff_0p1x':ranks[0],'rank_at_cutoff_10x':ranks[2],
          'rank_at_cutoff_100x':ranks[3],'rank_stable_0p1_to_100x':len(set(ranks))==1,
          'alpha0_training_mse':float(np.mean((train_prediction-y[train])**2))}
    return prediction,info


def compare_fit(kernel,y,cov,train,test,config):
    positive,edf=base.ridge_predictions(kernel,y,cov,train,test,LOW_ALPHAS)
    zero,info=minimum_norm(kernel,y,cov,train,test)
    mse=np.mean((positive-y[test,None])**2,axis=0)
    mse0=float(np.mean((zero-y[test])**2))
    denominator=max(float(mse[0]),1e-12)
    pred_range=float(np.max(abs(positive-positive[:,[0]])))
    relative_range=float((mse.max()-mse.min())/denominator)
    zero_max=float(np.max(abs(zero-positive[:,0])))
    info.update(n_train=len(train),n_test=len(test),alpha0_mse=mse0,floor_mse=float(mse[0]),
                low_band_mse_relative_range=relative_range,low_band_prediction_max_difference=pred_range,
                zero_vs_floor_prediction_max_difference=zero_max,
                zero_vs_floor_prediction_rmse=float(np.sqrt(np.mean((zero-positive[:,0])**2))),
                zero_vs_floor_mse_relative_difference=(mse0-mse[0])/denominator,
                original_floor_effective_df=float(edf[0]),
                low_band_plateau=bool(relative_range<=config['relative_mse_tolerance'] and pred_range<=config['prediction_tolerance_years']),
                zero_matches_floor=bool(zero_max<=config['prediction_tolerance_years'] and abs(mse0-mse[0])/denominator<=config['relative_mse_tolerance']))
    return positive,zero,mse,info


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repeat',type=int,default=0)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    started=time.time();config=json.loads(CONFIG.read_text())
    source=ROOT/'outputs/ridge_depth2080'
    target=ROOT/('outputs/smoke_plateau_alpha0' if args.smoke else 'outputs/ridge_plateau_alpha0')
    target.mkdir(parents=True,exist_ok=True)
    inputs=ROOT/'outputs/inputs';cohort=pd.read_csv(inputs/'cohort.csv');y=cohort.age_at_scan.to_numpy(float)
    column=base.select_depths(np.load(inputs/'column_log_profiles.npy',mmap_mode='r'))
    regional=base.select_depths(np.load(inputs/'regional_log_profiles.npy',mmap_mode='r'))
    if args.smoke:column=column[:,:4]
    splits_path=source/f'splits_repeat_{args.repeat:02d}.json'
    splits=json.loads(splits_path.read_text())
    original=pd.read_csv(source/f'oof_repeat_{args.repeat:02d}.csv')
    old_curves=pd.read_csv(source/f'inner_alpha_curves_repeat_{args.repeat:02d}.csv')
    lookup={sid:i for i,sid in enumerate(cohort.subject_id)}
    diagnostics=[];oof=[];pooled=[];curve=[]
    for analysis in ['primary','thickness_adjusted']:
        cov=np.column_stack([np.ones(len(y)),cohort.SUBJECT_SEX-1,cohort.protocol_p2,cohort.coverage_fraction])
        if analysis=='thickness_adjusted':cov=np.column_stack([cov,cohort.global_mean_thickness])
        for outer in range(5):
            records=[s for s in splits if s['analysis']==analysis and s['outer_fold']==outer]
            inner_loss=np.zeros((len(base.NAMES),8));inner_max=np.zeros((len(base.NAMES),2))
            n_validation=0
            for record in records:
                inner=record['inner_fold']
                train=np.array([lookup[s] for s in record['train_ids']]);test=np.array([lookup[s] for s in record['validation_ids']])
                matrices,_,_=base.kernels(column,regional,cov,train)
                if inner>=0:n_validation+=len(test)
                for j,name in enumerate(base.NAMES):
                    key={'analysis':analysis,'repeat':args.repeat,'outer_fold':outer,'inner_fold':inner,'representation':name}
                    prediction,zero,mse,info=compare_fit(matrices[name],y,cov,train,test,config)
                    diagnostics.append({**key,**info})
                    for alpha,value in zip(np.r_[0.,LOW_ALPHAS],np.r_[info['alpha0_mse'],mse]):
                        curve.append({**key,'alpha':float(alpha),'mse':float(value)})
                    if inner>=0:
                        inner_loss[j]+=len(test)*np.r_[info['alpha0_mse'],mse]
                        inner_max[j]=np.maximum(inner_max[j],[info['low_band_prediction_max_difference'],info['zero_vs_floor_prediction_max_difference']])
                    else:
                        old=original[original.analysis.eq(analysis)&original.outer_fold.eq(outer)&original.representation.eq(name)].set_index('subject_id').loc[cohort.subject_id.iloc[test]]
                        alpha=float(old.alpha.iloc[0])
                        selected,_=base.ridge_predictions(matrices[name],y,cov,train,test,[alpha])
                        reproduction=float(np.max(abs(selected[:,0]-old.prediction.to_numpy())))
                        if not args.smoke and reproduction>1e-7:
                            raise AssertionError(f'Original OOF reproduction error {reproduction}: {key}')
                        for i,sid in enumerate(cohort.subject_id.iloc[test]):
                            oof.append({**key,'subject_id':sid,'age':y[test[i]],
                                        'alpha0_prediction':float(zero[i]),'floor_prediction':float(prediction[i,0]),
                                        'selected_prediction':float(selected[i,0]),'cached_selected_prediction':float(old.prediction.iloc[i]),
                                        'selected_alpha':alpha,'baseline_prediction':float(old.baseline_prediction.iloc[i]),
                                        'alpha0_rank':info['rank'],'reproduction_max_error':reproduction})
            for j,name in enumerate(base.NAMES):
                losses=inner_loss[j]/n_validation
                old=old_curves[old_curves.analysis.eq(analysis)&old_curves.outer_fold.eq(outer)&old_curves.representation.eq(name)]
                oldfloor=float(old.loc[np.isclose(old.alpha,1e-6,rtol=1e-12,atol=0),'inner_mse'].iloc[0])
                if not args.smoke:np.testing.assert_allclose(losses[1],oldfloor,rtol=1e-8,atol=1e-8)
                best=float(old.inner_mse.min())
                relative_range=float((losses[1:].max()-losses[1:].min())/max(losses[1],1e-12))
                pooled.append({'analysis':analysis,'repeat':args.repeat,'outer_fold':outer,'representation':name,
                               'pooled_alpha0_mse':losses[0],'pooled_floor_mse':losses[1],
                               'original_best_inner_mse':best,'original_best_alpha':float(old.loc[old.inner_mse.idxmin(),'alpha']),
                               'alpha0_minus_best_relative_mse':(losses[0]-best)/max(best,1e-12),
                               'alpha0_competitive_with_original_optimum':bool(losses[0]<=best*(1+config['relative_mse_tolerance'])),
                               'low_band_relative_mse_range':relative_range,
                               'max_inner_low_band_prediction_difference':inner_max[j,0],
                               'max_inner_zero_floor_prediction_difference':inner_max[j,1],
                               'pooled_low_band_plateau':bool(relative_range<=config['relative_mse_tolerance'] and inner_max[j,0]<=config['prediction_tolerance_years'])})
            print(f'repeat={args.repeat} {analysis} outer={outer} elapsed={time.time()-started:.1f}s',flush=True)
    for stem,rows in [('fit_diagnostics',diagnostics),('oof',oof),('inner_pooled',pooled),('low_alpha_curves',curve)]:
        pd.DataFrame(rows).to_csv(target/f'{stem}_repeat_{args.repeat:02d}.csv',index=False)
    metadata={'status':'complete','repeat':args.repeat,'smoke':args.smoke,'elapsed_seconds':time.time()-started,
              'solver':'Moore-Penrose Gram inverse after projection onto covariate-orthogonal subspace; symmetric eigenvalue cutoff n_train*eps*lambda_max',
              'config_sha256':digest(CONFIG),'source_sha256':digest(__file__),
              'preprocessing_source_sha256':digest(Path(base.__file__)),
              'split_path':str(splits_path),'split_sha256':digest(splits_path),
              'input_sha256':{str(p):digest(p) for p in inputs.glob('*')},
              'original_oof_sha256':digest(source/f'oof_repeat_{args.repeat:02d}.csv'),
              'original_curves_sha256':digest(source/f'inner_alpha_curves_repeat_{args.repeat:02d}.csv'),
              'git_hash':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__}}
    (target/f'run_metadata_repeat_{args.repeat:02d}.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':main()
