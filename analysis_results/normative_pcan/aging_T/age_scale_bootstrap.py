"""Regional A8 PC1 trajectories and age rates; point fit (--draw -1) and A8 bootstrap draws (0..1999).
Record: AGE_SCALE_2026-12-06.md. Writes only into age_scale/; never touches a8_bootstrap/.
Run from repo root: python -m analysis_results.normative_pcan.aging_T.age_scale_bootstrap --draw N
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import pca_n, task4, task6, v4z
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design
from analysis_results.normative_pcan.aging_T.run_a8_bootstrap import SEED, N_DRAWS, align_basis

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'age_scale'
GRID = np.round(np.arange(350, 781) / 10, 1)            # 35.0 .. 78.0 by 0.1 y
H = 0.05
WILD = 20.     # diagnostic only: count of |T-eq| > 20 left after the support rule
MIN_YOUNG = 4  # A8 amendment 3 (A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md)


def labels():
    meta = task6.load(False)['metadata']
    hemi = (meta['hemisphere'].astype(str) + '_' + meta['dk_label_name'].astype(str)).to_numpy()
    bil = meta['dk_label_name'].astype(str).to_numpy()
    return hemi, bil


def region_mean(x, lab, names):
    """x (..., nodes) -> (..., regions), nan-ignoring."""
    return np.stack([np.nanmean(x[..., lab == r], axis=-1) for r in names], axis=-1)


def fit(draw):
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')
    young = np.flatnonzero(~c['older']); older = np.flatnonzero(c['older'])
    knots = v4z.spline_knots(c['age'])
    if draw < 0:                                            # point: run_a8_point.py
        sample, ys = np.arange(len(c['ids'])), young
        mu = pca_n.node_mean(ly[young])
        P, _ = pca_n.pca_basis(ly[young] - mu)
        assert P[:7, 1].mean() < P[14:, 1].mean()
        P[:, 1] *= -1
    else:                                                   # run_a8_bootstrap.replicate
        frozen = pd.read_csv(ROOT.parent.parent / 'figure6_modeling/outputs/pca_n/basis_loadings.csv')[['PC1', 'PC2', 'PC3']].to_numpy()
        frozen[:, 1] *= -1
        rng = np.random.default_rng(np.random.SeedSequence([SEED, draw]))
        ys = rng.choice(young, len(young), replace=True)
        os_ = rng.choice(older, len(older), replace=True)
        sample = np.r_[ys, os_]
        mu = pca_n.node_mean(ly[ys])
        P, _ = pca_n.pca_basis(ly[ys] - mu)
        P = align_basis(P, frozen)
    scores = ly @ P
    with np.errstate(invalid='ignore'):
        sd = np.nanstd(scores[ys], axis=0, ddof=1)
        my = np.nanmean(scores[ys], axis=0)
        thick = np.nanmean(c['thick'][sample], axis=0)
    n_sd_fb = 0
    if draw >= 0:
        bad = ~np.isfinite(sd) | (sd <= 0)
        n_sd_fb = int(bad.sum())
        if n_sd_fb:                                         # registered SD fallback
            with np.errstate(invalid='ignore'):
                sd[bad] = np.nanstd(scores[young], axis=0, ddof=1)[bad]
    model = v4z.fit_candidate(scores[sample], v4z.design(c, sample, 'Z2', knots),
                              c['age'][sample], c['weights'], hetero=True, scale='raw')['fit']
    ages = np.r_[GRID - H, GRID + H, 55., 75.]
    means, _, _ = task4.predict_depths(model, fixed_design(ages, thick, knots))
    teq = (means - my[None]) / sd[None]                     # ages x nodes x 3
    usable = np.isfinite(ly).all(-1) & np.isfinite(c['thick'])
    lowsup = usable[np.unique(ys)].sum(0) < MIN_YOUNG if draw >= 0 else np.zeros(usable.shape[1], bool)
    return c, scores, my, sd, teq, n_sd_fb, lowsup


def run(draw):
    OUT.mkdir(exist_ok=True)
    name = 'point.npz' if draw < 0 else f'draws/draw_{draw:04d}.npz'
    (OUT / 'draws').mkdir(exist_ok=True)
    c, scores, my, sd, teq, n_sd_fb, lowsup = fit(draw)
    n = len(GRID)
    lo, hi, d55, d75 = teq[:n, :, 0], teq[n:2 * n, :, 0], teq[-2, :, 0], teq[-1, :, 0]
    delta = d75 - d55
    with np.errstate(invalid='ignore'):
        wild = (np.abs(teq[..., 0]) > WILD).any(0)
    if draw >= 0:                                           # must reproduce the saved A8 draw
        with np.load(ROOT / 'a8_bootstrap' / f'draw_{draw:04d}.npz') as z:
            saved = z['delta_teq'][:, 0].astype(float)
        fb = ~np.isfinite(delta) | lowsup
        ok = ~fb
        assert np.allclose(delta[ok], saved[ok], rtol=2e-4, atol=2e-5), np.nanmax(np.abs(delta[ok] - saved[ok]))
    else:
        point = pd.read_csv(ROOT / 'a8_node_delta_point.csv').PC1_delta_T_equivalent.to_numpy()
        assert np.allclose(delta, point, rtol=1e-6, atol=1e-8)
        fb = np.zeros(len(delta), bool)
    node_ok = np.isfinite(lo).all(0) & np.isfinite(hi).all(0) & ~lowsup
    wild = wild & node_ok
    lo[:, ~node_ok] = np.nan; hi[:, ~node_ok] = np.nan     # nonfinite node: out of its region mean
    traj = (lo + hi) / 2
    rate = (hi - lo) / (2 * H) * 10                         # T-eq per decade
    hl, bl = labels()
    r68, r34 = np.unique(hl), np.unique(bl)
    assert len(r68) == 68 and len(r34) == 34
    out = dict(draw=draw, grid=GRID, n_sd_fallback=n_sd_fb, n_nonfinite_nodes=int((~node_ok).sum()), n_wild_nodes=int(wild.sum()), n_low_support_nodes=int(lowsup.sum()),
               n_delta_mismatch_skipped=int(fb.sum()), regions68=r68, regions34=r34,
               traj68=region_mean(traj, hl, r68).T.astype('f4'), rate68=region_mean(rate, hl, r68).T.astype('f4'),
               traj34=region_mean(traj, bl, r34).T.astype('f4'), rate34=region_mean(rate, bl, r34).T.astype('f4'))
    if draw < 0:                                            # participant regional scores for the scatter
        subj = (scores[..., 0] - my[None, :, 0]) / sd[None, :, 0]
        out.update(subj68=region_mean(subj, hl, r68), subj34=region_mean(subj, bl, r34), age=c['age'],
                   ids=c['ids'])
    tmp = OUT / (name + '.tmp.npz')
    np.savez_compressed(tmp, **out)
    tmp.replace(OUT / name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draw', type=int, required=True)
    p.add_argument('--count', type=int, default=1)
    a = p.parse_args()
    for d in range(a.draw, a.draw + a.count):
        assert -1 <= d < N_DRAWS
        if d >= 0 and (OUT / f'draws/draw_{d:04d}.npz').exists():
            continue
        run(d)
        print('done', d, flush=True)


if __name__ == '__main__':
    main()
