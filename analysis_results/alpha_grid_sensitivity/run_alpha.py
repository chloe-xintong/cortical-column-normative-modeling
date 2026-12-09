"""S3-6 (PLAN.md): refit R6 kernels; original rule (reproduction check), extended rule (bounds 1e-12..1e6) and pinv.
Task index: 0-19 representations (repeat; + R-col-pts-6), 20-339 spatial (R6 spatial task = index-20), 340-359 patch.
Output: oof/<stage>/<transform>/<label>/repeat_XX.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
AR = HERE.parent
sys.path.insert(0, str(AR / 'validation_pre_nm/task3/scripts'))
sys.path.insert(0, str(AR / 'depth_series'))
from pre_common import (CFG, ROOT, SCALES, SOURCE, cohort, covariates, matrix, select_alpha, splits,  # noqa: E402
                        streaming_kernel, transform)
from run_models import representation_kernels  # noqa: E402
from run_depth_series import make_col_pts6  # noqa: E402

ANALYSES = ['primary', 'thickness_adjusted']
LO, HI = -12., 6.
OLD_LO, OLD_HI = 1e-5, 1e5
EPS = np.finfo(float).eps


def ridge_cut(kernel, y, cov, train, test, alphas):
    """R6 ridge_predictions with null-space eigencomponents (λ <= λmax·n·eps) set to zero; alpha 0 = pinv."""
    nuisance = np.linalg.lstsq(cov[train], y[train], rcond=None)[0]
    r = y[train] - cov[train] @ nuisance
    ev, V = eigh(kernel[np.ix_(train, train)])
    ev = np.maximum(ev, 0.)
    keep = ev > ev.max() * len(train) * EPS
    coef = (V[:, keep].T @ r)[:, None] / (ev[keep, None] + np.asarray(alphas, float)[None, :])
    return cov[test] @ nuisance[:, None] + kernel[np.ix_(test, train)] @ (V[:, keep] @ coef)


def select_extended(loss_fn):
    cfg = CFG['alpha']
    lg = np.linspace(cfg['initial_log10_min'], cfg['initial_log10_max'], cfg['initial_count'])
    step = cfg['preserve_grid_spacing_log10']
    n = int(round(cfg['expansion_step_log10'] / step))
    ext = 0
    while True:
        loss = np.asarray(loss_fn(10 ** lg))
        assert np.isfinite(loss).all()
        best = int(np.argmin(loss))
        if 0 < best < len(lg) - 1:
            return 10 ** lg[best], ext, False
        if best == 0 and lg[0] <= LO + 1e-9 or best == len(lg) - 1 and lg[-1] >= HI - 1e-9:
            return 10 ** lg[best], ext, True
        new = lg[0] - step * np.arange(n, 0, -1) if best == 0 else lg[-1] + step * np.arange(1, n + 1)
        new = new[(new >= LO - 1e-9) & (new <= HI + 1e-9)]
        lg = np.sort(np.r_[lg, new])
        ext += 1


def fit(c, repeat, analysis, kernel_fn):
    y = c.age_at_scan.to_numpy(float)
    cov = covariates(c, analysis)
    rows = []
    for fold in range(CFG['cv']['outer_folds']):
        tr, te, inner = splits(c, repeat, fold)
        ik, fractions = [], []
        for it, iv in inner:
            m, f = kernel_fn(cov, it); ik.append(m); fractions.append(f)
        outer, f = kernel_fn(cov, tr); fractions.append(f)
        baseline = cov[te] @ np.linalg.lstsq(cov[tr], y[tr], rcond=None)[0]
        for name in outer:
            if name == 'R-col-pca-full':
                continue

            def losses(grid):
                total = np.zeros(len(grid))
                for (it, iv), mat in zip(inner, ik):
                    total += ((ridge_cut(mat[name], y, cov, it, iv, grid) - y[iv, None]) ** 2).sum(0)
                return total / len(tr)
            a_o, _, _, _ = select_alpha(losses)
            a_e, n_e, at_bound = select_extended(losses)
            p = ridge_cut(outer[name], y, cov, tr, te, [a_o, a_e, 0.])
            gate = True
            if name.startswith('R-col-pca-') and name[-1].isdigit():
                gate = all(q[int(name[-1]) - 1] >= CFG['inference']['pca_variance_gate'] for q in fractions)
            rows.append(pd.DataFrame(dict(
                analysis=analysis, repeat=repeat, outer_fold=fold, subject_id=c.subject_id.iloc[te].to_numpy(), age=y[te],
                representation=name, baseline_prediction=baseline, alpha_original=a_o, prediction_original=p[:, 0],
                alpha_extended=a_e, n_extensions_extended=n_e,
                extended_at_old_boundary=bool(np.isclose(a_e, OLD_LO) or np.isclose(a_e, OLD_HI)),
                extended_at_new_bound=at_bound, prediction_extended=p[:, 1], prediction_pinv=p[:, 2],
                variance_gate_passed=gate)))
        print(f'repeat={repeat} {analysis} fold={fold}', flush=True)
    return pd.concat(rows, ignore_index=True)


def main(task):
    t0 = time.time()
    c = cohort()
    if task < 20:
        stage, repeat, trans, label = 'representations', task, 'log', 'all_representations'
        column = np.asarray(np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')[c.source_row_index]).reshape(len(c), -1, 21)
        regional = np.load(SOURCE / 'DK_log.npy', mmap_mode='r')[c.source_row_index].reshape(len(c), 68, 21)
        pts = make_col_pts6(column)

        def kernel(cov, tr):
            k, f = representation_kernels(column, regional, cov, tr)
            z = transform(pts, cov, tr)
            k['R-col-pts-6'] = z @ z.T
            return k, f
    elif task < 340:
        t = task - 20
        stage, repeat, label, trans = 'spatial', t % 20, SCALES[(t % 160) // 20], ['log', 'raw'][t // 160]
        x, _ = matrix(c, label, trans)
        kernel = lambda cov, tr: ({label: streaming_kernel(x, cov, tr)}, np.array([]))  # noqa: E731
    else:
        stage, repeat, trans, label = 'patch', task - 340, 'log', 'patch'
        x, _ = matrix(c, label, trans)
        kernel = lambda cov, tr: ({'patch': streaming_kernel(x, cov, tr)}, np.array([]))  # noqa: E731
    out = HERE / 'oof' / stage / trans / label
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'repeat_{repeat:02d}.csv'
    if path.exists():
        print('exists', path); return
    d = pd.concat([fit(c, repeat, a, kernel) for a in ANALYSES], ignore_index=True).assign(transform=trans)
    # reproduction check against stored R6 OOF (and depth-series OOF for R-col-pts-6)
    ref = pd.read_csv(ROOT / stage / trans / label / f'repeat_{repeat:02d}' / 'oof_predictions.csv')
    if stage == 'representations':
        ref = pd.concat([ref, pd.read_csv(AR / f'depth_series/oof_six_depths/repeat_{repeat:02d}.csv')])
    m = d.merge(ref[['analysis', 'representation', 'subject_id', 'prediction', 'alpha']],
                on=['analysis', 'representation', 'subject_id'], how='left', validate='1:1')
    assert m.prediction.notna().all()
    d['check_alpha_equal'] = np.isclose(m.alpha_original, m.alpha, rtol=1e-9)
    d['check_pred_absdiff'] = (m.prediction_original - m.prediction).abs().to_numpy()
    d.to_csv(path, index=False)
    print(f'saved {path}; alpha equal {d.check_alpha_equal.mean():.4f}; max |pred diff| {d.check_pred_absdiff.max():.2e}; '
          f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    main(ap.parse_args().task)
