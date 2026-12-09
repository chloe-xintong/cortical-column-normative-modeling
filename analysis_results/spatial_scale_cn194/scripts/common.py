"""Shared paths and fold-local streaming kernel for unified spatial comparison."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.append(str(REPO / 'analysis_results/representation_step1/scripts'))
from prepare_inputs import FEATURE, PROFILES, digest
from run_analysis import ridge_predictions, transform

CONFIG = ROOT / 'config.json'
SCALES = json.loads(CONFIG.read_text())['scales']
INPUTS = ROOT / 'outputs/inputs'


def cohort():
    return pd.read_csv(INPUTS / 'cohort.csv')


def covariates(c, analysis='primary', intercept_only=False):
    if intercept_only:
        return np.ones((len(c), 1))
    cov = np.column_stack([np.ones(len(c)), c.SUBJECT_SEX.to_numpy(float)-1,
                           c.protocol_p2, c.coverage_fraction])
    return np.column_stack([cov, c.global_mean_thickness]) if analysis == 'thickness_adjusted' else cov


def splits(c, repeat, fold, old=False):
    # Construct every split in original CN196 ID space, then filter by ID.
    # Never apply the old random seed to a shortened array: that reassigns folds.
    original = pd.read_csv(REPO/'analysis_results/spatial_scale_unified/outputs/inputs/cohort.csv')
    ids = {sid:i for i,sid in enumerate(c.subject_id)}
    def retain(values):
        return np.asarray([ids[sid] for sid in values if sid in ids],dtype=int)
    if old:
        base=FEATURE.parent/'folds'
        outer=json.loads((base/'outer_folds.json').read_text())['folds'][fold]
        inners=json.loads((base/'inner_folds_by_outer_fold.json').read_text())['outer_folds'][str(fold)]['folds']
        tr,te=retain(outer['train_subject_ids']),retain(outer['test_subject_ids'])
        inner=[(retain(x['train_subject_ids']),retain(x['validation_subject_ids'])) for x in inners]
    else:
        otr,ote=list(KFold(5,shuffle=True,random_state=20261202+repeat).split(original))[fold]
        tr,te=retain(original.subject_id.iloc[otr]),retain(original.subject_id.iloc[ote])
        inner=[(retain(original.subject_id.iloc[otr[a]]),retain(original.subject_id.iloc[otr[b]]))
               for a,b in KFold(5,shuffle=True,random_state=20261202+repeat*101+fold+1).split(otr)]
    return tr,te,inner


def load_matrix(scale, md_transform):
    path = INPUTS / f'{scale}_{md_transform}.npy'
    x = np.load(path, mmap_mode='r')
    assert x.shape[0] == 194 and x.shape[1] % 21 == 0
    return x


def streaming_kernel(x, cov, train, chunk=32768, depths=None, imputation='mean'):
    """Same training-mean, nuisance, SD transform as representation_step1.

    Accumulate in float64 without materializing the full-resolution design.
    Feature chunks do not change any fitted univariate preprocessing step.
    """
    kernel = np.zeros((len(x), len(x)))
    # lstsq on cov once, rather than decomposing the identical cov in each chunk.
    projection = np.linalg.lstsq(cov[train], np.eye(len(train)), rcond=None)[0]
    for start in range(0, x.shape[1], chunk):
        stop = min(start+chunk, x.shape[1])
        indices = np.arange(start, stop)
        if depths is not None:
            indices = indices[np.isin(indices % 21, depths)]
        if not len(indices):
            continue
        a = np.asarray(x[:, indices], dtype=np.float64)
        observed = np.isfinite(a[train])
        count = observed.sum(axis=0)
        mean = np.divide(np.where(observed, a[train], 0).sum(axis=0), count,
                         out=np.zeros(a.shape[1]), where=count>0)
        if imputation == 'median':
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mean = np.nanmedian(np.where(observed, a[train], np.nan), axis=0)
            mean = np.where(np.isfinite(mean), mean, 0.)
        filled = np.where(np.isfinite(a), a, mean)
        residual = filled - cov @ (projection @ filled[train])
        center, sd = residual[train].mean(axis=0), residual[train].std(axis=0)
        sd[sd < 1e-12] = 1
        z = (residual-center)/sd
        kernel += z @ z.T
    return kernel


def fit_outer(x, c, repeat, fold, analysis='primary', intercept_only=False,
              old_alpha=False, old_split=False, depths=None, median=False, inner_mae=False):
    y = c.age_at_scan.to_numpy(float)
    cov = covariates(c, analysis, intercept_only)
    train, test, inner = splits(c, repeat, fold, old_split)
    alphas = np.logspace(-4, 6, 21) if old_alpha else np.logspace(-6, 8, 29)
    loss = np.zeros(len(alphas))
    for it, iv in inner:
        k = streaming_kernel(x, cov, it, depths=depths, imputation='median' if median else 'mean')
        pred, _ = ridge_predictions(k, y, cov, it, iv, alphas)
        loss += abs(pred-y[iv,None]).mean(axis=0) if inner_mae else ((pred-y[iv,None])**2).sum(axis=0)
    best = int(np.argmin(loss))
    k = streaming_kernel(x, cov, train, depths=depths, imputation='median' if median else 'mean')
    pred, edf = ridge_predictions(k, y, cov, train, test, [alphas[best]])
    baseline = cov[test] @ np.linalg.lstsq(cov[train], y[train], rcond=None)[0]
    frame = pd.DataFrame({'subject_id':c.subject_id.iloc[test].to_numpy(), 'age':y[test],
                          'prediction':pred[:,0], 'baseline_prediction':baseline,
                          'repeat':repeat, 'outer_fold':fold, 'analysis':analysis,
                          'alpha':alphas[best], 'alpha_at_lower':best==0,
                          'alpha_at_upper':best==len(alphas)-1, 'effective_df':edf[0]})
    curves = pd.DataFrame({'alpha':alphas, 'inner_score':loss/(len(inner) if inner_mae else len(train)), 'selection_metric':'mean_fold_mae' if inner_mae else 'pooled_mse', 'repeat':repeat,
                           'outer_fold':fold,'analysis':analysis})
    split = {'repeat':repeat,'outer_fold':fold,'train_ids':c.subject_id.iloc[train].tolist(),
             'test_ids':c.subject_id.iloc[test].tolist(), 'inner':[{'train_ids':c.subject_id.iloc[it].tolist(),
             'validation_ids':c.subject_id.iloc[iv].tolist()} for it,iv in inner]}
    return frame, curves, split
