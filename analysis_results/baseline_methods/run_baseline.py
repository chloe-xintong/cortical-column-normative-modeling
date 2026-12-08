"""S3-8 baseline-method ridge (PLAN.md sections 1-3 and revision 1, section 7).

Task = representation index * 20 + repeat. Primary covariates. Within one task the main, k = 50 and k = 20 versions share
folds (fit_kernel_set). Reduction: equal_dim.run_equal_dim.reduce, applied to every inner and outer training set.
The original R6 estimator is used (S3-6: Not sensitive). Reused representations (O1, O2, B2a, B6, B4) are checked
against the stored OOF predictions, and the run stops on any mismatch.
Output: oof/<rep>/repeat_XX.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
AR = HERE.parent
sys.path.insert(0, str(AR / 'validation_pre_nm/task3/scripts'))
sys.path.insert(0, str(AR / 'equal_dim'))
import pre_common as pc  # noqa: E402
from pre_common import SOURCE, cohort, fit_kernel_set, transform  # noqa: E402
from run_equal_dim import reduce  # noqa: E402

REPS = ['B1a', 'B1b', 'B2a', 'B2b', 'B3a', 'B3b', 'B4', 'B5', 'B6', 'B7', 'O1', 'O2', 'O3']
VERSIONS = {'main': None, 'k50': 50, 'k20': 20}
R6 = AR / 'validation_pre_nm/task3/representations/log/all_representations'
O2FS = AR / 'sampling_geometry_check/age_prediction'
REUSED = {'O1': (R6, 'R-col-full'), 'O2': (R6, 'R-col-pca-3'), 'B2a': (R6, 'R-reg-mean'), 'B6': (R6, 'R-reg-prof'),
          'B4': (O2FS, 'O2-FS')}


def load(c):
    sub = [np.load(HERE / f'features/subjects/{s}.npz') for s in c.subject_id]
    f = {k: np.stack([d[k] for d in sub]).astype(float) for k in ('thick_dk', 'thick_node', 'md_vol_dk')}
    col = np.asarray(np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')[c.source_row_index], float).reshape(len(c), -1, 21)
    reg = np.asarray(np.load(SOURCE / 'DK_log.npy', mmap_mode='r')[c.source_row_index], float).reshape(len(c), 68, 21)
    o2 = np.asarray(np.load(O2FS / 'ico4_o2fs_log.npy', mmap_mode='r')[c.source_row_index], float).reshape(len(c), -1, 21)
    return f, col, reg, o2


def dk_of_nodes():
    n = pd.read_csv(AR / 'figure6_modeling/outputs/depth_contrast_r9/node_mask.csv').sort_values('node_index')
    p = pd.read_csv(SOURCE / 'parcel_order.csv')
    p = p[p.scale.eq('DK')].sort_values('region_index')
    idx = dict(zip(p.hemisphere + '.' + p.name, p.region_index))
    assert len(n) == 4687 and len(p) == 68
    return (n.hemisphere + '.' + n.template_label_name).map(idx).to_numpy()   # NaN = not a DK region


def features(rep, c):
    f, col, reg, o2 = load(c)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        b3a = o2[:, :, 10]
        if rep == 'B3b':
            lab = dk_of_nodes()
            return np.column_stack([np.nanmean(b3a[:, lab == r], axis=1) for r in range(68)])
        return {'B1a': lambda: f['thick_dk'], 'B1b': lambda: f['thick_node'], 'B2a': lambda: np.nanmean(reg, axis=2),
                'B2b': lambda: f['md_vol_dk'], 'B3a': lambda: b3a, 'B4': lambda: o2.reshape(len(c), -1),
                'B5': lambda: np.column_stack([f['thick_dk'], f['md_vol_dk']]),
                'B6': lambda: reg.reshape(len(c), -1),
                'B7': lambda: np.column_stack([f['thick_dk'], reg.reshape(len(c), -1)]),
                'O1': lambda: col, 'O2': lambda: col,
                'O3': lambda: np.column_stack([col.reshape(len(c), -1), f['thick_node']])}[rep]()


def base_kernel(rep, x, cov, train):
    z = transform(x, cov, train)
    if rep == 'O2':   # R6 R-col-pca-3: depth basis from training rows
        values, basis = eigh(z[train].reshape(-1, 21).T @ z[train].reshape(-1, 21) / (len(train) * z.shape[1]))
        s = z @ basis[:, ::-1][:, :3]
        return sum(s[:, :, k] @ s[:, :, k].T for k in range(3))
    flat = z.reshape(len(z), -1)
    return flat @ flat.T


def run(rep, repeat):
    c = cohort()
    x = features(rep, c)
    versions = {'main': None} if rep == 'O2' else VERSIONS

    def kernel(cov, train):
        k = base_kernel(rep, x, cov, train)
        return {v: (k if n is None else reduce(k, train, n)[0]) for v, n in versions.items()}, np.array([])

    d = fit_kernel_set(c, repeat, 'primary', kernel)[0].rename(columns={'representation': 'version'})
    d.insert(0, 'representation', rep)
    if rep in REUSED:
        root, name = REUSED[rep]
        s = pd.read_csv(root / f'repeat_{repeat:02d}/oof_predictions.csv')
        s = s[s.analysis.eq('primary') & s.representation.eq(name)].set_index('subject_id').prediction
        m = d[d.version.eq('main')].set_index('subject_id').prediction
        err = float((m - s.loc[m.index]).abs().max())
        print(rep, repeat, 'reuse check max |diff|', err, flush=True)
        assert len(m) == len(s) == 193 and err < 1e-6, err
    out = HERE / 'oof' / rep / f'repeat_{repeat:02d}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print('done', rep, repeat, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    a = ap.parse_args()
    run(REPS[a.task // 20], a.task % 20)
