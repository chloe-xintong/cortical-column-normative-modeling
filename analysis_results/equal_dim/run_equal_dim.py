"""Equal-dimension sensitivity analysis: every representation reduced to the same number of principal components
(K = 50) inside each training fold, then the R6 ridge (validation_pre_nm/task3: cohort, folds, covariates, α rule).

Per training set (each inner and outer training set, exactly where R6 builds its kernel): features are preprocessed
as in R6 (pre_common.streaming_kernel: train-mean imputation, covariate residualization, train standardization), the
linear kernel K = Z Zᵀ is formed, and the top-K principal components of the training rows are obtained from the
eigen-decomposition of the training block K_tt = U Λ Uᵀ (equivalent to PCA of the train-centred Z[train]). All rows
are projected, S = K[:, train] U_K Λ_K^{-1/2}, and the reduced kernel S Sᵀ replaces K. Check stage `check`: with all
positive components retained, predictions equal R6 to numerical precision (ridge uses only K[·, train]).

Representations: spatial (log MD full profiles) DK, Schaefer100/200/400, ico3, ico4 (= 21-depth ico4 column),
ico5, fsaverage; depth (ico4) column mean and 6 depths (0, 4, ..., 20).
Outputs: oof/<rep>/repeat_XX.csv (primary and thickness_adjusted).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / 'validation_pre_nm/task3/scripts'))
from pre_common import SOURCE, cohort, fit_kernel_set, matrix, streaming_kernel  # noqa: E402

K = 50
REPS = ['DK', 'Schaefer100', 'Schaefer200', 'Schaefer400', 'ico3', 'ico4', 'ico5', 'fsaverage', 'col-mean', 'col-pts-6',
        'reg-mean']   # reg-mean added post hoc 2026-12-08 (tasks 200-219): DK region profile averaged over depth = R6 R-reg-mean


def reduce(k, train, n_comp):
    vals, vecs = np.linalg.eigh(k[np.ix_(train, train)])
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    pos = vals > vals[0] * 1e-10
    keep = np.flatnonzero(pos)[:n_comp] if n_comp else np.flatnonzero(pos)
    s = k[:, train] @ vecs[:, keep] / np.sqrt(vals[keep])
    return s @ s.T, len(keep)


def features(c, rep):
    if rep == 'reg-mean':
        reg = np.asarray(np.load(SOURCE / 'DK_log.npy', mmap_mode='r')[c.source_row_index], float).reshape(len(c), 68, 21)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(reg, axis=2)
    if rep in ('col-mean', 'col-pts-6'):
        col = np.asarray(np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')[c.source_row_index], float).reshape(len(c), -1, 21)
        if rep == 'col-mean':
            with np.errstate(invalid='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    return np.nanmean(col, axis=2)
        return col[:, :, [0, 4, 8, 12, 16, 20]].reshape(len(c), -1)
    return matrix(c, rep, 'log')[0]


def run(rep, repeat, n_comp, out):
    c = cohort()
    x = features(c, rep)
    dims = []
    def kernel(cov, train):
        k, d = reduce(streaming_kernel(x, cov, train), train, n_comp)
        dims.append(d)
        return {rep: k}, np.array([])
    frames = [fit_kernel_set(c, repeat, a, kernel)[0] for a in ['primary', 'thickness_adjusted']]
    d = pd.concat(frames, ignore_index=True).assign(n_components_min=min(dims), n_components_max=max(dims))
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)          # rep index * 20 + repeat
    ap.add_argument('--check', action='store_true')             # all components, compare with R6
    a = ap.parse_args()
    rep, repeat = REPS[a.task // 20], a.task % 20
    if a.check:
        out = HERE / 'check' / f'{rep}_repeat_{repeat:02d}.csv'
        run(rep, repeat, None, out)
        mine = pd.read_csv(out)
        if rep == 'reg-mean':
            r6 = pd.read_csv(HERE.parents[0] / f'validation_pre_nm/task3/representations/log/all_representations/repeat_{repeat:02d}/oof_predictions.csv')
            r6 = r6[r6.representation.eq('R-reg-mean')]
        else:
            r6 = pd.read_csv(HERE.parents[0] / f'validation_pre_nm/task3/spatial/log/{rep}/repeat_{repeat:02d}/oof_predictions.csv')
        m = mine.merge(r6[r6.analysis.isin(['primary', 'thickness_adjusted'])], on=['analysis', 'subject_id'], suffixes=('', '_r6'))
        print(rep, repeat, 'n', len(m), 'max |pred - R6|', float((m.prediction - m.prediction_r6).abs().max()),
              'alpha equal', bool((m.alpha == m.alpha_r6).all()))
    else:
        out = HERE / 'oof' / rep / f'repeat_{repeat:02d}.csv'
        if not out.exists():
            run(rep, repeat, K, out)
        print('done', rep, repeat, flush=True)
