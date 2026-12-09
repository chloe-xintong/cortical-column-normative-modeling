"""Depth gap decomposition: R6 setting, one change at a time (column mean and full column, primary).

Reuses existing code only:
- transform / ridge_predictions: representation_step1/scripts/run_analysis.py (imported by R6 too)
- R6 cohort, stratified splits and alpha expansion: validation_pre_nm/task3/scripts/pre_common.py
- round-2 cohort, KFold splits and fixed alpha grid: as in run_analysis.run_repeat / config_expanded.json
Features: spatial_scale_unified/outputs/inputs/ico4_log.npy (identical to round-2 column_log_profiles.npy
to 1.8e-15). Outputs: depth_gap_check/oof/<run>/repeat_XX.csv.
"""
import argparse
import os
import sys
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
AR = HERE.parent
sys.path.insert(0, str(AR / 'validation_pre_nm/task3/scripts'))
from pre_common import SOURCE, cohort, select_alpha, splits  # noqa: E402
from run_analysis import ridge_predictions, transform  # noqa: E402

ROUND2_GRID = np.logspace(-6, 8, 29)          # config_expanded.json ridge_alpha
# change flags: protocol, list196, list195, grid, kfold
RUNS = {
    'G0': set(),
    'G1': {'protocol'},
    'G2': {'list196'},
    'G2b': {'list195'},
    'G2c': {'add_d0343'},
    'G3': {'grid'},
    'G5': {'kfold'},
    'G4': {'protocol', 'list196', 'grid'},
    'G6': {'protocol', 'list196', 'grid', 'kfold'},
}


def load_cohort(flags):
    if 'list196' in flags:
        c = pd.read_csv(AR / 'representation_step1/outputs/inputs/cohort.csv')
        c['sex_binary'] = c.SUBJECT_SEX.astype(float) - 1       # round-2 encoding (D0343: 9 -> 8)
        c['source_row_index'] = np.arange(len(c))
        assert (pd.read_csv(SOURCE / 'cohort.csv').subject_id.values == c.subject_id.values).all()
        return c
    if 'add_d0343' in flags:                                     # R6 list + D0343 only, round-2 sex coding (8)
        r2 = load_cohort({'list196'})
        return r2[r2.subject_id.isin(set(cohort().subject_id) | {'D0343'})].reset_index(drop=True)
    return cohort('addback' if 'list195' in flags else 'main')


def cov_matrix(c, flags):
    cols = [np.ones(len(c)), c.sex_binary.to_numpy(float)]
    if 'protocol' in flags:
        cols.append(c.protocol_p2.to_numpy(float))              # round-2: P2 vs P1/P3/P4
    cols.append(c.coverage_fraction.to_numpy(float))
    return np.column_stack(cols)


def get_splits(c, repeat, fold, flags):
    if 'kfold' not in flags:
        return splits(c, repeat, fold)
    outer = list(KFold(5, shuffle=True, random_state=20261202 + repeat).split(np.arange(len(c))))
    tr, te = outer[fold]
    inner = [(tr[a], tr[b]) for a, b in KFold(5, shuffle=True, random_state=20261202 + repeat * 101 + fold + 1).split(tr)]
    return tr, te, inner


def kernels(column, cov, train):
    with np.errstate(invalid='ignore'):
        mean = np.nanmean(column, axis=2)
    z = transform(mean, cov, train)
    out = {'R-col-mean': z @ z.T}
    z = transform(column, cov, train).reshape(len(column), -1)
    out['R-col-full'] = z @ z.T
    return out


def run(name, repeat):
    flags = RUNS[name]
    c = load_cohort(flags)
    y = c.age_at_scan.to_numpy(float)
    cov = cov_matrix(c, flags)
    src = np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')
    column = np.asarray(src[c.source_row_index], float).reshape(len(c), -1, 21)
    rows = []
    for fold in range(5):
        tr, te, inner = get_splits(c, repeat, fold, flags)
        ik = [kernels(column, cov, it) for it, _ in inner]
        outer = kernels(column, cov, tr)
        baseline = cov[te] @ np.linalg.lstsq(cov[tr], y[tr], rcond=None)[0]
        for rep in outer:
            def losses(grid):
                total = np.zeros(len(grid))
                for (it, iv), k in zip(inner, ik):
                    p, _ = ridge_predictions(k[rep], y, cov, it, iv, grid)
                    total += ((p - y[iv, None]) ** 2).sum(0)
                return total / len(tr)
            if 'grid' in flags:
                loss = losses(ROUND2_GRID)
                b = int(np.argmin(loss))
                alpha, boundary = float(ROUND2_GRID[b]), b in (0, len(ROUND2_GRID) - 1)
            else:
                alpha, _, boundary, _ = select_alpha(losses)
            pred, _ = ridge_predictions(outer[rep], y, cov, tr, te, [alpha])
            rows.append(pd.DataFrame(dict(run=name, repeat=repeat, outer_fold=fold, subject_id=c.subject_id.iloc[te].to_numpy(),
                                          age=y[te], representation=rep, prediction=pred[:, 0], baseline_prediction=baseline,
                                          alpha=alpha, alpha_at_boundary=boundary)))
    out = HERE / 'oof' / name
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out / f'repeat_{repeat:02d}.csv', index=False)
    print(name, repeat, 'done', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, choices=list(RUNS))
    p.add_argument('--repeat', type=int, required=True)
    a = p.parse_args()
    run(a.run, a.repeat)
