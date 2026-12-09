"""20–80% depth-only PCA, column contrast and Ridge age prediction, CN196.

All representations share each outer and inner split. Missing features are
training-mean imputed before covariate regression. PCA pools standardized
training subject/node profiles with equal weight; no post-PCA rescaling.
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
import sklearn
from scipy.linalg import eigh
from sklearn.model_selection import KFold

from prepare_inputs import ROOT, digest

NAMES = ['R-reg-mean', 'R-reg-prof', 'R-col-mean', 'R-col-full'] + [f'R-col-pca-{k}' for k in range(1, 5)] + ['R-col-pca-full', 'R-contrast']
ALPHAS = np.logspace(-6, 8, 29)
DEPTH_INDICES = np.arange(4, 17)


def select_depths(x):
    if x.shape[-1] != 21:
        raise ValueError("Expected the original 21-depth input")
    return x[..., DEPTH_INDICES]


def contrast_features(column):
    if column.shape[-1] != 13:
        raise ValueError("Contrast expects selected indices 4..16")
    # Original indices 4..7 and 13..16 become 0..3 and 9..12.
    # Require all four depths in each block; fold-local imputation follows.
    return np.mean(column[..., :4], axis=-1) - np.mean(column[..., 9:13], axis=-1)


def transform(x, cov, train):
    """Fit imputation, nuisance regression and standardization on train only."""
    shape = x.shape
    flat = x.reshape(len(x), -1)
    observed = np.isfinite(flat[train])
    mean = np.divide(np.where(observed, flat[train], 0.).sum(axis=0),
                     observed.sum(axis=0), out=np.zeros(flat.shape[1]), where=observed.sum(axis=0)>0)
    filled = np.where(np.isfinite(flat), flat, mean)
    nuisance = np.linalg.lstsq(cov[train], filled[train], rcond=None)[0]
    residual = filled - cov @ nuisance
    center = residual[train].mean(axis=0)
    scale = residual[train].std(axis=0)
    scale[scale < 1e-12] = 1.
    return ((residual-center)/scale).reshape(shape)


def kernels(column, regional, cov, train):
    """Return all-subject kernels using training-only feature transforms."""
    values = {}
    for name, x in [('R-reg-mean', np.nanmean(regional, axis=2)),
                    ('R-reg-prof', regional.reshape(len(regional), -1)),
                    ('R-col-mean', np.nanmean(column, axis=2)),
                    ('R-contrast', contrast_features(column))]:
        z = transform(x, cov, train)
        values[name] = z @ z.T
    z = transform(column, cov, train)
    flat = z.reshape(len(z), -1)
    values['R-col-full'] = flat @ flat.T
    training_profiles = z[train].reshape(-1, 13)
    # Each node has zero training mean after residualization and scaling.
    covariance = training_profiles.T @ training_profiles / len(training_profiles)
    eigenvalues, basis = eigh(covariance)
    eigenvalues, basis = eigenvalues[::-1], basis[:, ::-1]
    error = np.max(np.abs(basis.T @ basis - np.eye(13)))
    if error >= 1e-8:
        raise AssertionError(f'Nonorthogonal PCA basis: {error}')
    fraction = np.cumsum(np.maximum(eigenvalues, 0)) / np.maximum(eigenvalues, 0).sum()
    projected = z @ basis[:, :4]
    accumulated = np.zeros((len(z), len(z)))
    for k in range(1, 5):
        scores = projected[:, :, k-1]
        accumulated = accumulated + scores @ scores.T
        values[f'R-col-pca-{k}'] = accumulated.copy()
    # Full orthogonal projection has the identical Gram matrix. Test separately
    # against explicit projection in test_pipeline.py; avoid duplicated fitting.
    values['R-col-pca-full'] = values['R-col-full']
    return values, fraction, float(error)


def ridge_predictions(kernel, y, cov, train, test, alphas):
    nuisance = np.linalg.lstsq(cov[train], y[train], rcond=None)[0]
    residual = y[train] - cov[train] @ nuisance
    eigenvalues, vectors = eigh(kernel[np.ix_(train, train)])
    eigenvalues = np.maximum(eigenvalues, 0.)
    weights = vectors @ ((vectors.T @ residual)[:, None] / (eigenvalues[:, None] + np.asarray(alphas)[None, :]))
    predictions = cov[test] @ nuisance[:, None] + kernel[np.ix_(test, train)] @ weights
    return predictions, (eigenvalues[:, None]/(eigenvalues[:, None]+np.asarray(alphas)[None, :])).sum(axis=0)


def run_repeat(column, regional, cohort, repeat, out, smoke=False, alphas=None, config_path=None):
    started = time.time()
    alphas = ALPHAS if alphas is None else np.asarray(alphas)
    y = cohort.age_at_scan.to_numpy(float)
    n = len(y)
    # Save explicit IDs for every split, including all inner training sets.
    outer = list(KFold(5, shuffle=True, random_state=20261202+repeat).split(y))
    split_log, rows, diagnostic, curve = [], [], [], []
    for adjusted in [False, True]:
        cov = np.column_stack([np.ones(n), cohort.SUBJECT_SEX.to_numpy(float)-1,
                               cohort.protocol_p2, cohort.coverage_fraction])
        if adjusted:
            cov = np.column_stack([cov, cohort.global_mean_thickness])
        label = 'thickness_adjusted' if adjusted else 'primary'
        for fold, (train, test) in enumerate(outer):
            inner = list(KFold(5, shuffle=True, random_state=20261202+repeat*101+fold+1).split(train))
            losses = np.zeros((len(NAMES), len(alphas)))
            for inner_fold, (itr, iva) in enumerate(inner):
                it, iv = train[itr], train[iva]
                matrices, fraction, error = kernels(column, regional, cov, it)
                split_log.append({'analysis': label, 'outer_fold': fold, 'inner_fold': inner_fold,
                                  'train_ids': cohort.subject_id.iloc[it].tolist(), 'validation_ids': cohort.subject_id.iloc[iv].tolist()})
                diagnostic.append({'analysis': label, 'outer_fold': fold, 'inner_fold': inner_fold,
                                   'orthogonality_error': error, **{f'variance_k{k}': float(fraction[k-1]) for k in range(1, 14)}})
                for j, name in enumerate(NAMES):
                    prediction, _ = ridge_predictions(matrices[name], y, cov, it, iv, alphas)
                    losses[j] += ((prediction-y[iv, None])**2).sum(axis=0)
            best = np.argmin(losses, axis=1)
            for j, name in enumerate(NAMES):
                for alpha, mse in zip(alphas, losses[j]/len(train)):
                    curve.append({'analysis':label,'repeat':repeat,'outer_fold':fold,
                                  'representation':name,'alpha':float(alpha),'inner_mse':float(mse)})
            matrices, fraction, error = kernels(column, regional, cov, train)
            split_log.append({'analysis': label, 'outer_fold': fold, 'inner_fold': -1,
                              'train_ids': cohort.subject_id.iloc[train].tolist(), 'validation_ids': cohort.subject_id.iloc[test].tolist()})
            diagnostic.append({'analysis': label, 'outer_fold': fold, 'inner_fold': -1,
                               'orthogonality_error': error, **{f'variance_k{k}': float(fraction[k-1]) for k in range(1, 14)}})
            beta = np.linalg.lstsq(cov[train], y[train], rcond=None)[0]
            baseline = cov[test] @ beta
            for j, name in enumerate(NAMES):
                alpha = alphas[best[j]]
                prediction, edf = ridge_predictions(matrices[name], y, cov, train, test, [alpha])
                k = (13 if name == 'R-col-pca-full' else int(name[-1])) if name.startswith('R-col-pca-') else None
                eligible = True if k is None else bool(fraction[k-1] >= .95)
                # A fixed-k representation is confirmatory only if it passes
                # every inner-training gate as well as this outer-training gate.
                if k:
                    eligible = eligible and all(d[f'variance_k{k}'] >= .95 for d in diagnostic[-6:])
                for index, pred, base in zip(test, prediction[:, 0], baseline):
                    rows.append({'analysis': label, 'repeat': repeat, 'outer_fold': fold,
                                 'subject_id': cohort.subject_id.iloc[index], 'age': y[index],
                                 'representation': name, 'prediction': float(pred), 'baseline_prediction': float(base),
                                 'alpha': float(alpha), 'alpha_at_boundary': bool(best[j] in [0, len(alphas)-1]),
                                 'alpha_at_lower':bool(best[j]==0),'alpha_at_upper':bool(best[j]==len(alphas)-1),
                                 'effective_df': float(edf[0]), 'variance_gate_passed': eligible,
                                 'pca_k': k})
            print(f'repeat={repeat} {label} outer={fold} elapsed={time.time()-started:.1f}s', flush=True)
    pd.DataFrame(rows).to_csv(out / f'oof_repeat_{repeat:02d}.csv', index=False)
    pd.DataFrame(diagnostic).assign(repeat=repeat).to_csv(out / f'pca_repeat_{repeat:02d}.csv', index=False)
    pd.DataFrame(curve).to_csv(out / f'inner_alpha_curves_repeat_{repeat:02d}.csv',index=False)
    (out / f'splits_repeat_{repeat:02d}.json').write_text(json.dumps(split_log))
    inputs = list((ROOT/'outputs/inputs').glob('*'))
    metadata = {'status': 'complete', 'repeat': repeat, 'seed': 20261202+repeat,
                'n_subjects': n, 'smoke': smoke, 'alpha_grid': alphas.tolist(), 'outer_splits': 5, 'inner_splits': 5,
                'model': 'ridge', 'pca': 'shared 13-depth orthonormal basis on original indices 4..16; training-only covariance of residualized standardized profiles',
                'input_sha256': {str(p): digest(p) for p in inputs},
                'source_sha256': digest(Path(__file__)), 'depth_indices': DEPTH_INDICES.tolist(),
                'contrast_outer_indices': [4,5,6,7], 'contrast_inner_indices': [13,14,15,16],
                'git_hash': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__},
                'elapsed_seconds': time.time()-started}
    if config_path is not None:
        metadata['config_path'] = str(config_path)
        metadata['config_sha256'] = digest(config_path)
    (out / f'run_metadata_repeat_{repeat:02d}.json').write_text(json.dumps(metadata, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--alpha-log10-min',type=float,default=-6)
    parser.add_argument('--alpha-log10-max',type=float,default=8)
    parser.add_argument('--alpha-count',type=int,default=29)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--config',type=Path,default=ROOT/'config_depth2080.json')
    args = parser.parse_args()
    inp = ROOT / 'outputs/inputs'
    cohort = pd.read_csv(inp/'cohort.csv')
    column = select_depths(np.load(inp/'column_log_profiles.npy', mmap_mode='r'))
    regional = select_depths(np.load(inp/'regional_log_profiles.npy', mmap_mode='r'))
    out = args.output_dir or ROOT / ('outputs/smoke_depth2080' if args.smoke else 'outputs/ridge_depth2080')
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        column = column[:, :4, :]
    alphas = np.logspace(args.alpha_log10_min,args.alpha_log10_max,args.alpha_count)
    if args.config:
        config = json.loads(args.config.read_text())
        assert config['depth_indices'] == DEPTH_INDICES.tolist()
        specification = config['ridge_alpha']
        expected = np.logspace(specification['log10_min'],specification['log10_max'],specification['count'])
        np.testing.assert_array_equal(alphas,expected)
    run_repeat(column, regional, cohort, args.repeat, out, args.smoke, alphas, args.config)


if __name__ == '__main__':
    main()
