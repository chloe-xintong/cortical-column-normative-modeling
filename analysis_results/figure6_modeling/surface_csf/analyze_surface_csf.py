"""B2-B4, B6 (SURFACE_CSF_2026-12-06.md). Stages: b2 | b3 | b4 | b6. Outputs in outputs/surface_csf/."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v2sim'))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9  # noqa: E402
from analysis_results.normative_pcan.aging_T import run_a9  # noqa: E402
from analyze import load_c, subset  # noqa: E402  (v2sim/analyze.py)
from common import FM, nodes  # noqa: E402
from posthoc import spin_setup  # noqa: E402
from r9_node_strata import node_fit, B_DRAWS, B_SEED  # noqa: E402

OUT = FM / 'outputs/surface_csf'
A8 = HERE.parents[1] / 'normative_pcan/aging_T'


def stack():
    c = load_c()
    arr = np.full((len(c['ids']), 4687, 21), np.nan, np.float32)
    for i, sid in enumerate(c['ids']):
        with np.load(OUT / 'subjects' / f'{sid}.npz') as z:
            assert np.array_equal(z['node_index'], np.arange(4687))
            v = z['csf'].astype(np.float32)
            v[~z['valid_geometry']] = np.nan
            arr[i] = v
    return c, arr


def slopes_per_year(age, v, w=None):
    """Per-node OLS slope on age (per year); v (n, N) with NaN; w bootstrap counts."""
    w = np.ones(len(age)) if w is None else w
    W = w[:, None] * np.isfinite(v)
    a = np.broadcast_to(age[:, None], v.shape)
    sw = W.sum(0)
    am = (W * a).sum(0) / sw
    vm = (W * np.nan_to_num(v)).sum(0) / sw
    da = a - am
    return (W * da * (np.nan_to_num(v) - vm)).sum(0) / (W * da * da).sum(0), sw


def outer_mean(arr):
    o = arr[..., :8]
    ok = np.isfinite(o).all(-1)
    return np.where(ok, o.mean(-1), np.nan)


def stage_b2():
    c, arr = stack()
    np.save(OUT / 'surface_csf_by_subject_depth.npy', arr)
    om = outer_mean(arr)
    np.save(OUT / 'surface_csf_outer_by_subject.npy', om)
    slope, n = slopes_per_year(c['age'].astype(float), om)
    slope[n < 3] = np.nan
    pd.DataFrame({'node_position': np.arange(4687), 'surface_csf_age_slope_per_year': slope, 'n_subjects': n.astype(int)}).to_csv(
        OUT / 'surface_csf_slope_map.csv', index=False)
    fast = pd.read_csv(A8 / 'a9_outer_csf_age_slope.csv').csf_age_slope_per_year.to_numpy()
    ok = np.isfinite(fast) & np.isfinite(slope)
    print('nodes with slope', np.isfinite(slope).sum(), ' median outer surface CSF', np.nanmedian(om),
          ' FAST median', np.nanmedian(np.load(A8 / 'a9_outer_csf_by_subject.npy')),
          ' median slope surface/FAST', np.median(slope[ok]), np.median(fast[ok]))


def geometry(keep):
    import nibabel.freesurfer.io as fsio
    nd = nodes()[keep].reset_index(drop=True)
    out = {}
    for name in ('sulc', 'curv'):
        v = np.full(len(nd), np.nan)
        for h in ('lh', 'rh'):
            ix = np.flatnonzero(nd.hemisphere.eq(h))
            v[ix] = fsio.read_morph_data(str(run_a9.FS / f'{h}.{name}'))[nd.fsaverage_vertex_id.to_numpy(int)[ix]]
        out[name] = v
    pos = pd.read_csv(FM / 'outputs/task6/t_layer/positions.csv')
    meta = pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    labels = (meta.hemisphere + '_' + meta.dk_label_name).to_numpy(str)[keep]
    return out, labels


def resid(y, cov):
    Z = np.column_stack([np.ones(len(y))] + cov)
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def spin_p(obs, null):
    return (1 + np.sum(np.abs(null) >= abs(obs))) / (len(null) + 1)


def outcome_maps(keep):
    """Point maps and bootstrap maps (draws x nodes) on the 4,517 nodes: A8 PC1-3 Δ, R9 slopes A, B."""
    pt = pd.read_csv(A8 / 'a8_node_delta_point.csv')
    maps, boots = {}, {}
    for j in (1, 2, 3):
        maps[f'A8_PC{j}'] = pt[f'PC{j}_delta_T_equivalent'].to_numpy(float)[keep]
    a8b = np.empty((2000, keep.sum(), 3), np.float32)
    for i in range(2000):
        with np.load(A8 / 'a8_bootstrap' / f'draw_{i:04d}.npz') as z:
            a8b[i] = z['delta_teq'][keep]
    # A8 amendment 3 (A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md): cells with < 4 distinct usable young -> missing
    from analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap import support_flags
    fl = support_flags()[:, keep]
    print('A8 support rule: flagged cells inside the B3 mask =', int(fl.sum()), flush=True)
    a8b[fl] = np.nan
    for j in (1, 2, 3):
        boots[f'A8_PC{j}'] = a8b[..., j - 1]
    c = load_c(); c5 = subset(c, keep); y = c5['y'].astype(float)
    pt9 = node_fit(y, c5, np.ones(len(c5['ids'])))
    saved = pd.read_csv(FM / 'outputs/r9_node_strata/node_slopes.csv')
    assert np.allclose(pt9['A'], saved.slope_A) and np.allclose(pt9['B'], saved.slope_B)
    rng = np.random.default_rng(B_SEED); n = len(c5['ids'])
    bb = {m: np.empty((B_DRAWS, keep.sum()), np.float32) for m in 'AB'}
    for d in range(B_DRAWS):
        f = node_fit(y, c5, np.bincount(rng.integers(0, n, n), minlength=n).astype(float))
        for m in 'AB':
            bb[m][d] = f[m]
    for m in 'AB':
        maps[f'R9_{m}'], boots[f'R9_{m}'] = pt9[m], bb[m]
    return maps, boots, c5


def stage_b3():
    keep = nodes().in_mask.to_numpy(bool)
    x = pd.read_csv(OUT / 'surface_csf_slope_map.csv').surface_csf_age_slope_per_year.to_numpy(float)[keep]
    assert np.isfinite(x).all(), 'surface CSF slope missing on R9 nodes'
    geo, labels = geometry(keep)
    maps, boots, c5 = outcome_maps(keep)
    with np.errstate(invalid='ignore'):
        thick = np.nanmean(c5['thick'], 0)
    spins = spin_setup(keep)
    order = np.lexsort((np.arange(len(x)), x))
    bins = np.empty(len(x), int)
    for k, ix in enumerate(np.array_split(order, 5)):
        bins[ix] = k
    qrows, crows, prow = [], [], []
    sulc_r = resid(geo['sulc'], [x, thick])
    null_sulc = [sulc_r[ix] for ix in spins]
    for name, v in maps.items():
        b = boots[name]
        for k in range(5):
            ok = bins == k
            lo, hi = np.percentile(np.nanmean(b[:, ok], 1), [2.5, 97.5])
            qrows.append(dict(outcome=name, quintile=k + 1, n_nodes=int(ok.sum()), value=v[ok].mean(), ci95_low=lo, ci95_high=hi))
        for dm in (False, True):
            xx = run_a9.demean(x, labels) if dm else x
            vv = run_a9.demean(v, labels) if dm else v
            obs = run_a9.corr(xx, vv)
            bc = np.array([run_a9.corr(xx, run_a9.demean(bi.astype(float), labels) if dm else bi) for bi in b])
            null = np.array([run_a9.corr(run_a9.demean(x[ix], labels) if dm else x[ix], vv) for ix in spins])
            crows.append(dict(outcome=name, predictor='surface_csf_slope', dk_demeaned=dm, rho=obs,
                              ci95_low=np.percentile(bc, 2.5), ci95_high=np.percentile(bc, 97.5), spin_p=spin_p(obs, null)))
        vr = resid(v, [x, thick])
        obs = run_a9.corr(sulc_r, vr)
        null = np.array([run_a9.corr(s, vr) for s in null_sulc])
        prow.append(dict(outcome=name, controls='surface CSF slope + local thickness', rho_partial_sulc=obs, spin_p=spin_p(obs, null),
                         rho_raw_sulc=run_a9.corr(geo['sulc'], v)))
        print('done', name, flush=True)
    for nm, df in (('b3_quintiles.csv', qrows), ('b3_correlations.csv', crows), ('b3_partial_sulc.csv', prow)):
        pd.DataFrame(df).to_csv(OUT / nm, index=False)
        print(pd.DataFrame(df).round(4).to_string())


def stage_b4():
    keep = nodes().in_mask.to_numpy(bool)
    c = load_c(); age = c['age'].astype(float)
    so = np.load(OUT / 'surface_csf_outer_by_subject.npy')[:, keep]
    fo = np.load(A8 / 'a9_outer_csf_by_subject.npy')[:, keep].astype(float)
    s, _ = slopes_per_year(age, so); f, _ = slopes_per_year(age, fo)
    geo, _ = geometry(keep)
    spins = spin_setup(keep)
    ok = np.isfinite(s) & np.isfinite(f)
    assert ok.all()
    rho = run_a9.corr(s, f)
    null = np.array([run_a9.corr(s[ix], f) for ix in spins])
    rng = np.random.default_rng(B_SEED); n = len(age)
    sulc = geo['sulc']
    order = np.lexsort((np.arange(len(sulc)), sulc))
    bins = np.empty(len(sulc), int)
    for k, ix in enumerate(np.array_split(order, 5)):
        bins[ix] = k
    bs = np.empty((B_DRAWS, 5, 2))
    for d in range(B_DRAWS):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        sb, _ = slopes_per_year(age, so, w); fb, _ = slopes_per_year(age, fo, w)
        for k in range(5):
            bs[d, k] = sb[bins == k].mean(), fb[bins == k].mean()
    rows = []
    for k in range(5):
        diff = bs[:, k, 0] - bs[:, k, 1]
        rows.append(dict(sulc_quintile=k + 1, surface=s[bins == k].mean(), fast=f[bins == k].mean(),
                         difference=s[bins == k].mean() - f[bins == k].mean(),
                         diff_ci95_low=np.percentile(diff, 2.5), diff_ci95_high=np.percentile(diff, 97.5)))
    pd.DataFrame(rows).to_csv(OUT / 'b4_surface_vs_fast_by_sulc.csv', index=False)
    (OUT / 'b4_surface_vs_fast.json').write_text(json.dumps({'rho_spearman': rho, 'spin_p': spin_p(rho, null), 'n_nodes': int(ok.sum())}, indent=1))
    print('rho', round(rho, 4), 'spin p', spin_p(rho, null)); print(pd.DataFrame(rows).round(6).to_string())


def stage_b6():
    keep = nodes().in_mask.to_numpy(bool)
    c = load_c(); c5 = subset(c, keep)
    y = c5['y'].astype(float) * r9.UNIT                               # n x N x 21
    csf = np.load(OUT / 'surface_csf_by_subject_depth.npy')[:, keep].astype(float)
    T = c5['thick']
    n, N, _ = y.shape
    a = np.broadcast_to(c5['age'][:, None] / 10, (n, N)); fem = np.broadcast_to((c5['sex'] == 2).astype(float)[:, None], (n, N))
    comp = np.isfinite(y).all(-1) & np.isfinite(csf).all(-1) & np.isfinite(T)   # same rows for both versions

    def solve(cols, yv, W):
        X = np.stack(cols, -1).transpose(1, 0, 2)
        Wt = W.T
        XtX = np.einsum('nik,ni,nil->nkl', X, Wt, X)
        Xty = np.einsum('nik,ni,ni->nk', X, Wt, yv.T)
        return np.linalg.solve(XtX, Xty[..., None])[:, 1, 0]

    def fit(w):
        W = w[:, None] * comp
        base = [np.ones((n, N)), a, fem, np.nan_to_num(T)]
        out = {}
        for k in range(21):
            yk = np.nan_to_num(y[..., k])
            out[('depth', k, 'unadjusted')] = solve(base, yk, W).mean()
            out[('depth', k, 'csf_adjusted')] = solve(base + [np.nan_to_num(csf[..., k])], yk, W).mean()
        o, i = y[..., list(r9.OUTER)].mean(-1), y[..., list(r9.INNER)].mean(-1)
        C, R = np.nan_to_num(o - i), np.nan_to_num(y.mean(-1))
        co, ci = np.nan_to_num(csf[..., list(r9.OUTER)].mean(-1)), np.nan_to_num(csf[..., list(r9.INNER)].mean(-1))
        for m, extra in (('A', []), ('B', [R])):
            out[('R9', m, 'unadjusted')] = solve(base + extra, C, W).mean()
            out[('R9', m, 'csf_adjusted')] = solve(base + extra + [co, ci], C, W).mean()
        return out

    point = fit(np.ones(n))
    rng = np.random.default_rng(B_SEED)
    draws = []
    for d in range(B_DRAWS):
        draws.append(fit(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)))
        if d % 200 == 0:
            print('b6 boot', d, flush=True)
    rows = []
    for key, v in point.items():
        b = np.array([dd[key] for dd in draws])
        rows.append(dict(kind=key[0], index=key[1], version=key[2], slope=v, ci95_low=np.percentile(b, 2.5), ci95_high=np.percentile(b, 97.5)))
    df = pd.DataFrame(rows)
    # paired ratio adjusted / unadjusted
    for key in [k for k in point if k[2] == 'unadjusted']:
        adj = (key[0], key[1], 'csf_adjusted')
        rb = np.array([dd[adj] / dd[key] for dd in draws])
        df.loc[len(df)] = dict(kind=key[0], index=key[1], version='ratio_adjusted_over_unadjusted', slope=point[adj] / point[key],
                               ci95_low=np.percentile(rb, 2.5), ci95_high=np.percentile(rb, 97.5))
    df.to_csv(OUT / 'b6_joint_regression.csv', index=False)
    print(df[df.kind.eq('R9')].round(5).to_string())
    print(df[df.kind.eq('depth')].pivot(index='index', columns='version', values='slope').round(5).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['b2', 'b3', 'b4', 'b6'], required=True)
    s = ap.parse_args().stage
    {'b2': stage_b2, 'b3': stage_b3, 'b4': stage_b4, 'b6': stage_b6}[s]()
