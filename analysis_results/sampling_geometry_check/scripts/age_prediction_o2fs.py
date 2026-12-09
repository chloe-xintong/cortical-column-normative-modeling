"""Age prediction: O2-FS versus O3 full 21-depth ico4 columns (R-col-full), R6 PRE-NM configuration.

Reuses analysis_results/validation_pre_nm/task3/scripts/pre_common.py unchanged: CN193 cohort,
5 outer folds x 20 repeats, 5 inner folds, covariates, log-MD transform, adaptive alpha grid,
Ridge kernel fit. O2-FS features: log(X_o2fs_ico4_md) aligned to the R6 source rows, built
exactly as ico4_log.npy is from X_ico4_md (verified). Each repeat also refits O3 and asserts
equality with the stored R6 R-col-full predictions.

  --stage build              write the aligned O2-FS log matrix
  --stage fit --task R       repeat R (0-19)
  --stage summarize          R6 metrics + paired subject bootstrap (O2-FS vs O3)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'analysis_results/validation_pre_nm/task3/scripts'))
import pre_common as pc  # noqa: E402
import summarize as r6s  # noqa: E402

OUT = ROOT / 'analysis_results/sampling_geometry_check/age_prediction'
F5 = Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs')
O2 = F5 / 'option2_fs_baselines/features'
STORED = pc.ROOT / 'representations/log/all_representations'


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(pc.SOURCE / 'cohort.csv')
    order = pd.read_csv(O2 / 'subject_order.csv')
    assert pc.digest(O2 / 'subject_order.csv') == pc.digest(F5 / 'features/subject_order.csv')
    pos = order.reset_index().set_index('subject_id').loc[src.subject_id, 'index'].to_numpy()
    # check the recipe on O3: ico4_log == float32(log(X_ico4_md)) with NaN for non-positive
    o3 = np.asarray(np.load(F5 / 'features/matrices/X_ico4_md.npy', mmap_mode='r')[pos], float)
    ref = np.load(pc.SOURCE / 'ico4_log.npy')
    rec = np.log(np.where(o3 > 0, o3, np.nan)).astype(ref.dtype)
    assert np.array_equal(np.isnan(rec), np.isnan(ref)) and np.nanmax(np.abs(rec - ref)) < 1e-5
    x = np.asarray(np.load(O2 / 'matrices/X_o2fs_ico4_md.npy', mmap_mode='r')[pos], float)
    np.save(OUT / 'ico4_o2fs_log.npy', np.log(np.where(x > 0, x, np.nan)).astype(ref.dtype))
    print('built', x.shape, 'recipe max diff', float(np.nanmax(np.abs(rec - ref))))


def fit(repeat):
    c = pc.cohort('main')
    o2 = np.asarray(np.load(OUT / 'ico4_o2fs_log.npy', mmap_mode='r')[c.source_row_index]).reshape(len(c), -1, 21)
    o3 = np.asarray(np.load(pc.SOURCE / 'ico4_log.npy', mmap_mode='r')[c.source_row_index]).reshape(len(c), -1, 21)

    def kernel(cov, train):
        out = {}
        for name, col in (('O3', o3), ('O2-FS', o2)):
            z = pc.transform(col, cov, train)
            flat = z.reshape(len(z), -1)
            out[name] = flat @ flat.T
        return out, np.array([])

    frame, curves, logs, _ = pc.fit_kernel_set(c, repeat, 'primary', kernel)
    stored = pd.read_csv(STORED / f'repeat_{repeat:02d}/oof_predictions.csv')
    stored = stored[(stored.analysis == 'primary') & (stored.representation == 'R-col-full')].set_index('subject_id').prediction
    mine = frame[frame.representation == 'O3'].set_index('subject_id').prediction
    err = float(np.abs(mine - stored.loc[mine.index]).max())
    assert err < 1e-8, err
    d = OUT / f'repeat_{repeat:02d}'
    d.mkdir(parents=True, exist_ok=True)
    frame.to_csv(d / 'oof_predictions.csv', index=False)
    curves.to_csv(d / 'inner_alpha_curves.csv', index=False)
    (d / 'run_metadata.json').write_text(json.dumps(dict(status='complete', repeat=repeat, n=len(c),
                                         o3_reproduction_max_abs_diff=err, config_hash=pc.digest(pc.CONFIG))) + '\n')
    print('repeat', repeat, 'O3 reproduction', err)


def summarize():
    d = pd.concat([pd.read_csv(OUT / f'repeat_{r:02d}/oof_predictions.csv') for r in range(20)], ignore_index=True)
    assert d.groupby(['representation', 'subject_id']).repeat.nunique().eq(20).all()
    d['se'] = (d.prediction - d.age) ** 2
    d['base_se'] = (d.baseline_prediction - d.age) ** 2
    d['ae'] = (d.prediction - d.age).abs()
    d['transform'] = 'log'
    stores, metrics = r6s.stores_and_metrics(d, OUT)
    store = stores[('primary', 'log')]
    cmp = pd.DataFrame([r6s.comparison(store, 'O2-FS', 'O3', test='two_sided_difference')])
    metrics.to_csv(OUT.parent / 'age_prediction_o2fs_vs_o3_metrics.csv', index=False)
    cmp.to_csv(OUT.parent / 'age_prediction_o2fs_vs_o3_comparison.csv', index=False)
    print(metrics[['representation', 'n_subjects', 'delta_r2', 'ci95_low', 'ci95_high', 'mae', 'pearson_r']].round(4).to_string())
    print(cmp.round(4).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['build', 'fit', 'summarize'], required=True)
    ap.add_argument('--task', type=int)
    a = ap.parse_args()
    {'build': build, 'summarize': summarize}.get(a.stage, lambda: fit(a.task))()
