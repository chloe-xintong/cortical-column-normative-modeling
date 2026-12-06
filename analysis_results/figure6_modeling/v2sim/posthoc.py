"""V2 post-hoc descriptive analyses a-d (V2_POSTHOC_2026-12-06.md). Primary condition only.

Stages
  abc    a: depth-wise age slopes (paired bootstrap); b: node maps + sim-vs-obs spin correlations;
         c: simulated maps vs A9 CSF increase (spin).
  draw   d: one A8-style stratified bootstrap draw (--draw k), observed and simulated with the same participants.
  d      d: summarize the draws (whole-cortex unit-matched Δ, ratio, CIs).
PC2 sign: positive = outer MD higher (A8 orientation; PCA-N basis PC2 multiplied by -1).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9, pca_n, task4, v4z  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a8_bootstrap import align_basis  # noqa: E402
from analysis_results.normative_pcan.aging_T import run_a9  # noqa: E402
from analyze import bases, load_c, load_sim, subset  # noqa: E402
from common import OUT, REPO, git_hash, nodes, sha256  # noqa: E402

COND = 'A_primary_ventricle_median_primary_md'
PH = OUT / 'posthoc'
A9 = REPO / 'analysis_results/normative_pcan/aging_T'
D_SEED, D_DRAWS = 20261206, 2000


def data():
    c = load_c()
    keep = nodes().in_mask.to_numpy(bool)
    P, Pa = bases(c)
    c5 = subset(c, keep)
    sim = load_sim(c5['ids'], COND, keep)
    obs = c5['y'].astype(float).copy()
    miss = ~np.isfinite(sim) | ~np.isfinite(obs)
    sim[miss], obs[miss] = np.nan, np.nan
    return c5, keep, Pa, obs, sim


def node_delta(c, ly, P, young_rows, sample, ref_sd=None):
    """A8 node Δ(55→75) per PC and young SD (rows of young_rows); fit on rows `sample`."""
    scores = ly @ P
    with np.errstate(invalid='ignore'):
        sd = np.nanstd(scores[young_rows], 0, ddof=1) if ref_sd is None else ref_sd
        thick = np.nanmean(c['thick'][sample], 0)
    knots = v4z.spline_knots(c['age'])
    fit = v4z.fit_candidate(scores[sample], v4z.design(c, sample, 'Z2', knots), c['age'][sample], c['weights'],
                            hetero=True, scale='raw')
    ages = np.unique(np.r_[np.linspace(c['age'].min(), c['age'].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(fit['fit'], fixed_design(ages, thick, knots))
    i55, i75 = np.searchsorted(ages, [55., 75.])
    with np.errstate(divide='ignore', invalid='ignore'):
        return (means[i75] - means[i55]) / sd, sd


def r9_node_map(c, y):
    o, i, _ = r9.contrast(np.where(np.isfinite(y).all(-1, keepdims=True), y, np.nan), r9.OUTER, r9.INNER)
    C = (o - i) * r9.UNIT
    a = c['age'] / 10
    out = np.full(C.shape[1], np.nan)
    for n in range(C.shape[1]):
        t = c['thick'][:, n]
        ok = np.isfinite(C[:, n]) & np.isfinite(t)
        x = np.column_stack([np.ones(ok.sum()), a[ok] - a[ok].mean(), (c['sex'][ok] == 2).astype(float), t[ok] - t[ok].mean()])
        out[n] = np.linalg.lstsq(x, C[ok, n], rcond=None)[0][1]
    return out


def spin_setup(keep):
    pos = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/task6/t_layer/positions.csv')
    meta = pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    nd = nodes()
    assert np.array_equal(meta.fsaverage_vertex_id, nd.fsaverage_vertex_id) and np.array_equal(meta.hemisphere, nd.hemisphere)
    meta = meta[keep].reset_index(drop=True)
    hemis = meta.hemisphere.to_numpy(str)
    coords = np.empty((len(meta), 3))
    import nibabel.freesurfer.io as fsio
    for h in ('lh', 'rh'):
        ix = np.flatnonzero(hemis == h)
        sph, _ = fsio.read_geometry(str(run_a9.FS / f'{h}.sphere'))
        coords[ix] = sph[meta.fsaverage_vertex_id.to_numpy(int)[ix]]
    coords /= np.linalg.norm(coords, axis=1)[:, None]
    rng = np.random.default_rng(run_a9.SEED)
    return [run_a9.spin_maps(coords, hemis, rng) for _ in range(run_a9.N_SPINS)]


def spin_corr(x, y, spins):
    ok = np.isfinite(x) & np.isfinite(y)
    rho = run_a9.corr(x[ok], y[ok])
    null = []
    for ix in spins:
        xs = x[ix]
        m = np.isfinite(xs) & np.isfinite(y)
        null.append(run_a9.corr(xs[m], y[m]))
    null = np.array(null)
    return rho, (1 + np.sum(np.abs(null) >= abs(rho))) / (len(null) + 1), int(ok.sum())


def stage_abc():
    PH.mkdir(parents=True, exist_ok=True)
    c, keep, Pa, obs, sim = data()
    # a. depth-wise slopes
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        comp = np.isfinite(obs).all(-1)
        mo = np.nanmean(np.where(comp[..., None], obs, np.nan), 1) * r9.UNIT       # 193 x 21
        ms = np.nanmean(np.where(comp[..., None], sim, np.nan), 1) * r9.UNIT
    f = pd.DataFrame({'age_decade': c['age'] / 10, 'sex': c['sex'], 'thickness': c['r9_thickness']})
    x = r9.design(f, 'A').to_numpy()
    idx = np.random.default_rng(r9.SEED).integers(len(x), size=(r9.DRAWS, len(x)))
    rows = []
    for k in range(21):
        bo, bs = r9.beta_age(mo[:, k], x), r9.beta_age(ms[:, k], x)
        do = np.array([r9.beta_age(mo[i, k], x[i]) for i in idx])
        ds = np.array([r9.beta_age(ms[i, k], x[i]) for i in idx])
        rows.append(dict(depth_index=k, depth_fraction=k / 20, beta_obs=bo, obs_ci_low=np.quantile(do, .025),
                         obs_ci_high=np.quantile(do, .975), beta_sim=bs, sim_ci_low=np.quantile(ds, .025),
                         sim_ci_high=np.quantile(ds, .975), ratio_sim_over_obs=bs / bo,
                         ratio_ci_low=np.quantile(ds / do, .025), ratio_ci_high=np.quantile(ds / do, .975)))
    pd.DataFrame(rows).to_csv(PH / 'a_depthwise_age_slopes.csv', index=False)
    print('a done', flush=True)
    # b. maps
    young = np.flatnonzero(~c['older'])
    allr = np.arange(len(c['ids']))
    lo, ls = np.log(obs), np.log(sim)
    d_obs, sd_obs = node_delta(c, lo, Pa, young, allr)
    d_sim, _ = node_delta(c, ls, Pa, young, allr, ref_sd=sd_obs)
    r_obs, r_sim = r9_node_map(c, obs), r9_node_map(c, sim)
    maps = pd.DataFrame({'node_index': np.flatnonzero(keep), **{f'PC{j+1}_delta_teq_obs': d_obs[:, j] for j in range(3)},
                         **{f'PC{j+1}_delta_teq_sim': d_sim[:, j] for j in range(3)}, 'R9_A_slope_obs': r_obs, 'R9_A_slope_sim': r_sim})
    maps.to_csv(PH / 'b_node_maps.csv', index=False)
    spins = spin_setup(keep)
    csf = pd.read_csv(A9 / 'a9_outer_csf_age_slope.csv').csf_age_slope_per_year.to_numpy(float)[keep]
    out = []
    for name in ['PC1_delta_teq', 'PC2_delta_teq', 'PC3_delta_teq', 'R9_A_slope']:
        rho, p, n = spin_corr(maps[f'{name}_sim'].to_numpy(), maps[f'{name}_obs'].to_numpy(), spins)
        out.append(dict(analysis='b_sim_vs_obs', map=name, rho_spearman=rho, spin_p=p, n_nodes=n))
        for lab in ('sim', 'obs'):
            rho, p, n = spin_corr(csf, maps[f'{name}_{lab}'].to_numpy(), spins)
            out.append(dict(analysis=f'c_csf_increase_vs_{lab}', map=name, rho_spearman=rho, spin_p=p, n_nodes=n))
    pd.DataFrame(out).to_csv(PH / 'bc_spatial_correlations.csv', index=False)
    (PH / 'abc_metadata.json').write_text(json.dumps({'condition': COND, 'n_spins': run_a9.N_SPINS, 'spin_seed': run_a9.SEED,
        'boot_draws': r9.DRAWS, 'boot_seed': r9.SEED, 'pc2_sign': 'positive = outer higher', 'git_hash': git_hash(),
        'source_sha256': sha256(__file__)}, indent=1))
    print(pd.DataFrame(out).round(4).to_string())


def stage_draw(draw):
    dest = PH / 'd_draws' / f'draw_{draw:04d}.npz'
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    c, keep, Pa, obs, sim = data()
    lo, ls = np.log(obs), np.log(sim)
    young, older = np.flatnonzero(~c['older']), np.flatnonzero(c['older'])
    rng = np.random.default_rng(np.random.SeedSequence([D_SEED, draw]))
    ys = rng.choice(young, len(young), replace=True)
    os_ = rng.choice(older, len(older), replace=True)
    sample = np.r_[ys, os_]
    basis, _ = pca_n.pca_basis(lo[ys] - pca_n.node_mean(lo[ys]))
    basis = align_basis(basis, Pa)
    with np.errstate(invalid='ignore'):
        sd = np.nanstd(lo[ys] @ basis, 0, ddof=1)
        sd_full = np.nanstd(lo[young] @ basis, 0, ddof=1)
    bad = ~np.isfinite(sd) | (sd <= 0)                    # A8 bootstrap fallback: original young SD
    sd[bad] = sd_full[bad]
    d_obs, _ = node_delta(c, lo, basis, ys, sample, ref_sd=sd)
    d_sim, _ = node_delta(c, ls, basis, ys, sample, ref_sd=sd)
    np.savez_compressed(dest, draw=draw, delta_teq_obs=d_obs.astype(np.float32), delta_teq_sim=d_sim.astype(np.float32),
                        n_sd_fallback=int(bad.sum()))


def stage_d():
    c, keep, Pa, obs, sim = data()
    young = np.flatnonzero(~c['older'])
    allr = np.arange(len(c['ids']))
    po, sd = node_delta(c, np.log(obs), Pa, young, allr)
    ps, _ = node_delta(c, np.log(sim), Pa, young, allr, ref_sd=sd)
    wo, ws = np.nanmean(po, 0), np.nanmean(ps, 0)
    files = sorted((PH / 'd_draws').glob('draw_*.npz'))
    assert len(files) == D_DRAWS, len(files)
    bo, bs = [], []
    for f in files:
        with np.load(f) as z:
            bo.append(np.nanmean(z['delta_teq_obs'], 0)); bs.append(np.nanmean(z['delta_teq_sim'], 0))
    bo, bs = np.array(bo), np.array(bs)
    rows = [dict(pc=j + 1, delta_teq_obs=wo[j], obs_ci_low=np.quantile(bo[:, j], .025), obs_ci_high=np.quantile(bo[:, j], .975),
                 delta_teq_sim=ws[j], sim_ci_low=np.quantile(bs[:, j], .025), sim_ci_high=np.quantile(bs[:, j], .975),
                 ratio_sim_over_obs=ws[j] / wo[j], ratio_ci_low=np.quantile(bs[:, j] / bo[:, j], .025),
                 ratio_ci_high=np.quantile(bs[:, j] / bo[:, j], .975)) for j in range(3)]
    pd.DataFrame(rows).to_csv(PH / 'd_a8_unit_matched_delta.csv', index=False)
    print(pd.DataFrame(rows).round(4).to_string())


def batched_slopes(Y, X, M):
    """Per-node OLS slope of column 1 of X; Y (p, nodes, j), X (p, nodes, k), M (p, nodes) row mask."""
    w = M.astype(float)
    Y0, X0 = np.nan_to_num(Y), np.nan_to_num(X)
    xtx = np.einsum('pnk,pnl,pn->nkl', X0, X0, w)
    xty = np.einsum('pnk,pnj,pn->nkj', X0, Y0, w)
    return np.linalg.solve(xtx, xty)[:, 1, :]


def stage_ef():
    c, keep, Pa, obs, sim = data()
    young = ~c['older']
    n = len(c['ids'])
    idx = np.random.default_rng(r9.SEED).integers(n, size=(r9.DRAWS, n))
    # E1: whole-cortex depth slopes on log scale, projected onto the A8 basis
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        comp = np.isfinite(obs).all(-1)
        mo = np.nanmean(np.where(comp[..., None], obs, np.nan), 1)
        ms = np.nanmean(np.where(comp[..., None], sim, np.nan), 1)
    scale = mo.mean(0)                                                    # observed mean MD per depth
    f = pd.DataFrame({'age_decade': c['age'] / 10, 'sex': c['sex'], 'thickness': c['r9_thickness']})
    x = r9.design(f, 'A').to_numpy()
    def e1(i):
        bo = np.linalg.lstsq(x[i], mo[i], rcond=None)[0][1] / scale
        bs = np.linalg.lstsq(x[i], ms[i], rcond=None)[0][1] / scale
        return bo @ Pa, bs @ Pa
    allr = np.arange(n)
    e1o, e1s = e1(allr)
    e1b = np.array([np.divide(*e1(i)[::-1]) for i in idx])                # sim/obs per draw
    # E2/E3: node-level PC-score slopes
    So, Ss = np.log(obs) @ Pa, np.log(sim) @ Pa                           # p x nodes x 3
    with np.errstate(invalid='ignore'):
        sd = np.nanstd(So[young], 0, ddof=1)
    X = np.stack([np.ones_like(c['thick']), np.broadcast_to((c['age'] / 10)[:, None], c['thick'].shape),
                  np.broadcast_to((c['sex'] == 2).astype(float)[:, None], c['thick'].shape), c['thick']], -1)
    M = np.isfinite(So).all(-1) & np.isfinite(Ss).all(-1) & np.isfinite(c['thick'])
    def e23(i):
        bo, bs = batched_slopes(So[i], X[i], M[i]), batched_slopes(Ss[i], X[i], M[i])
        return bo.mean(0), bs.mean(0), (bo / sd).mean(0), (bs / sd).mean(0)
    e2o, e2s, e3o, e3s = e23(allr)
    e2b, e3b = [], []
    for k, i in enumerate(idx):
        a_, b_, c_, d_ = e23(i)
        e2b.append(b_ / a_); e3b.append(d_ / c_)
        if k % 1000 == 0:
            print('ef boot', k, flush=True)
    e2b, e3b = np.array(e2b), np.array(e3b)
    a8 = pd.read_csv(OUT / 'a8_delta_55_75.csv').query("condition == @COND").pivot(index='pc', columns='data', values='delta_teq_55_75')
    rows = []
    for j in range(3):
        for step, o, s_, b in (('E1 whole-cortex depth slopes projected', e1o, e1s, e1b), ('E2 node PC slopes, mean', e2o, e2s, e2b),
                               ('E3 node PC slopes / young SD, mean', e3o, e3s, e3b)):
            rows.append(dict(pc=j + 1, step=step, obs=o[j], sim=s_[j], ratio_sim_over_obs=s_[j] / o[j],
                             ratio_ci_low=np.nanquantile(b[:, j], .025), ratio_ci_high=np.nanquantile(b[:, j], .975)))
        rows.append(dict(pc=j + 1, step='A8 Z2 Δ55-75 unit-matched', obs=a8.loc[j + 1, 'obs'], sim=a8.loc[j + 1, 'sim'],
                         ratio_sim_over_obs=a8.loc[j + 1, 'sim'] / a8.loc[j + 1, 'obs']))
    pd.DataFrame(rows).to_csv(PH / 'e_consistency.csv', index=False)
    print(pd.DataFrame(rows).round(4).to_string(), flush=True)
    # f: geometry-controlled correlations
    maps = pd.read_csv(PH / 'b_node_maps.csv')
    nd = nodes()[keep].reset_index(drop=True)
    import nibabel.freesurfer.io as fsio
    geo = {'thickness': np.nanmean(c['thick'], 0)}
    for name in ('sulc', 'curv'):
        v = np.full(len(nd), np.nan)
        for h in ('lh', 'rh'):
            ix = np.flatnonzero(nd.hemisphere.eq(h))
            v[ix] = fsio.read_morph_data(str(run_a9.FS / f'{h}.{name}'))[nd.fsaverage_vertex_id.to_numpy(int)[ix]]
        geo[name] = v
    spins = spin_setup(keep)
    def resid(y, cov):
        Z = np.column_stack([np.ones(len(y))] + cov)
        ok = np.isfinite(y) & np.isfinite(Z).all(1)
        r = np.full(len(y), np.nan)
        r[ok] = y[ok] - Z[ok] @ np.linalg.lstsq(Z[ok], y[ok], rcond=None)[0]
        return r
    out = []
    sets = {'thickness': ['thickness'], 'sulc': ['sulc'], 'curv': ['curv'], 'all three': ['thickness', 'sulc', 'curv']}
    for name in ['PC1_delta_teq', 'PC2_delta_teq', 'PC3_delta_teq', 'R9_A_slope']:
        for lab, keys in sets.items():
            cov = [geo[k] for k in keys]
            rs, ro = resid(maps[f'{name}_sim'].to_numpy(), cov), resid(maps[f'{name}_obs'].to_numpy(), cov)
            rho, p, nn = spin_corr(rs, ro, spins)
            out.append(dict(map=name, regressed_out=lab, rho_spearman=rho, spin_p=p, n_nodes=nn))
    pd.DataFrame(out).to_csv(PH / 'f_geometry_controlled_correlations.csv', index=False)
    print(pd.DataFrame(out).round(4).to_string())


def stage_g():
    """g (V2_POSTHOC addendum 2): young-CN PCA basis on depths 4-16 (log MD, node-wise young-mean centring, as PCA-N,
    4,687 nodes); E1-style depth-slope vectors of (a) on 4-16, log scale, projected; paired bootstrap of sim/obs."""
    c_full = load_c()
    ly = task4.transform_profiles(c_full['y'], 'log')[..., 4:17]
    young = ~c_full['older']
    Pg, ev = pca_n.pca_basis(ly[young] - pca_n.node_mean(ly[young]))
    Pg = Pg[:, :3].copy()
    if Pg[:4, 1].mean() < Pg[-4:, 1].mean():          # PC2 positive = outer higher
        Pg[:, 1] *= -1
    if Pg[[0, -1], 2].mean() < Pg[5:8, 2].mean():      # PC3 positive = ends higher than middle
        Pg[:, 2] *= -1
    depth = np.arange(4, 17)
    pd.DataFrame({'depth_index': depth, 'depth_fraction': depth / 20, **{f'PC{j+1}': Pg[:, j] for j in range(3)}}).to_csv(
        PH / 'g_middepth_basis_loadings.csv', index=False)
    pd.DataFrame({'component': np.arange(1, len(ev) + 1), 'variance_fraction': ev}).to_csv(PH / 'g_middepth_variance.csv', index=False)
    c, keep, Pa, obs, sim = data()
    n = len(c['ids'])
    idx = np.random.default_rng(r9.SEED).integers(n, size=(r9.DRAWS, n))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        comp = np.isfinite(obs).all(-1)
        mo = np.nanmean(np.where(comp[..., None], obs, np.nan), 1)
        ms = np.nanmean(np.where(comp[..., None], sim, np.nan), 1)
    scale = mo.mean(0)
    f = pd.DataFrame({'age_decade': c['age'] / 10, 'sex': c['sex'], 'thickness': c['r9_thickness']})
    x = r9.design(f, 'A').to_numpy()
    def proj(i):
        bo = (np.linalg.lstsq(x[i], mo[i], rcond=None)[0][1] / scale)[4:17]
        bs = (np.linalg.lstsq(x[i], ms[i], rcond=None)[0][1] / scale)[4:17]
        return bo @ Pg, bs @ Pg
    po, ps = proj(np.arange(n))
    boot = np.array([np.concatenate(proj(i)) for i in idx])
    bo_, bs_ = boot[:, :3], boot[:, 3:]
    rows = [dict(pc=j + 1, variance_fraction=ev[j], obs=po[j], obs_ci_low=np.quantile(bo_[:, j], .025), obs_ci_high=np.quantile(bo_[:, j], .975),
                 sim=ps[j], sim_ci_low=np.quantile(bs_[:, j], .025), sim_ci_high=np.quantile(bs_[:, j], .975),
                 ratio_sim_over_obs=ps[j] / po[j], ratio_ci_low=np.quantile(bs_[:, j] / bo_[:, j], .025),
                 ratio_ci_high=np.quantile(bs_[:, j] / bo_[:, j], .975)) for j in range(3)]
    pd.DataFrame(rows).to_csv(PH / 'g_middepth_projection.csv', index=False)
    print(pd.DataFrame({'depth': depth / 20, 'PC1': Pg[:, 0], 'PC2': Pg[:, 1], 'PC3': Pg[:, 2]}).round(3).to_string())
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['abc', 'draw', 'd', 'ef', 'g'], required=True)
    ap.add_argument('--draw', type=int)
    a = ap.parse_args()
    {'abc': stage_abc, 'd': stage_d, 'ef': stage_ef, 'g': stage_g}.get(a.stage, lambda: stage_draw(a.draw))()
