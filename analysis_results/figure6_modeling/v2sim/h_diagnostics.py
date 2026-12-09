"""Diagnostics for h (V2_POSTHOC addendum 3b). No existing result is changed; outputs go to
outputs/v2_simulation/posthoc/h_middepth_a8/diag_*.csv.

--stage ladder    g -> h step by step with the mid-depth (4-16) basis, same steps as e (E1 -> E2 -> E3 -> Z2):
                  E1 whole-cortex mean MD per depth, linear age slope, /observed mean MD, projected (= g);
                  E1-log as E1 but node-mean of log MD (log scale before averaging);
                  E2 node-level linear PC-score slopes (age/10, sex, local thickness), mean over nodes;
                  E3 E2 / observed young SD per node (T-equivalent units), mean over nodes;
                  Z2 Δ55-75 raw score units (no SD), mean over nodes;
                  Z2 Δ55-75 / young SD, mean over nodes (= h point);
                  plus, for E2 and Z2, the median of node-wise ratios (ratio first, then summary).
                  Paired participant bootstrap for E1/E1-log/E2/E3 (10,000 draws, seed 1969, as e/g).
--stage fallback  where the SD and Δ fallbacks of the h draws occur, and whole-cortex Δ / V2 ratio CIs without those draws.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9, task4, v4z  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a8_bootstrap import SEED  # noqa: E402
from posthoc import PH, batched_slopes, data  # noqa: E402
from middepth_a8 import DEPTHS, HO, N_DRAWS, frozen_basis  # noqa: E402


def z2_delta_raw(c, ly, P, sample):
    """Z2 Δ(55→75) per node in raw score units (as posthoc.node_delta without the SD division)."""
    scores = ly @ P
    with np.errstate(invalid='ignore'):
        thick = np.nanmean(c['thick'][sample], 0)
    knots = v4z.spline_knots(c['age'])
    fit = v4z.fit_candidate(scores[sample], v4z.design(c, sample, 'Z2', knots), c['age'][sample], c['weights'],
                            hetero=True, scale='raw')
    ages = np.unique(np.r_[np.linspace(c['age'].min(), c['age'].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(fit['fit'], fixed_design(ages, thick, knots))
    i55, i75 = np.searchsorted(ages, [55., 75.])
    return means[i75] - means[i55]


def stage_ladder(n_boot=None):
    Pg = frozen_basis()
    c, keep, _, obs, sim = data()
    obs, sim = obs[..., DEPTHS], sim[..., DEPTHS]
    young = ~c['older']
    n = len(c['ids'])
    allr = np.arange(n)
    idx = np.random.default_rng(r9.SEED).integers(n, size=(r9.DRAWS, n))[:n_boot]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        comp = np.isfinite(obs).all(-1)
        mo = np.nanmean(np.where(comp[..., None], obs, np.nan), 1)
        ms = np.nanmean(np.where(comp[..., None], sim, np.nan), 1)
        lmo = np.nanmean(np.where(comp[..., None], np.log(obs), np.nan), 1)
        lms = np.nanmean(np.where(comp[..., None], np.log(sim), np.nan), 1)
    scale = mo.mean(0)
    f = pd.DataFrame({'age_decade': c['age'] / 10, 'sex': c['sex'], 'thickness': c['r9_thickness']})
    x = r9.design(f, 'A').to_numpy()

    def e1(i):
        bo = np.linalg.lstsq(x[i], mo[i], rcond=None)[0][1] / scale
        bs = np.linalg.lstsq(x[i], ms[i], rcond=None)[0][1] / scale
        lo = np.linalg.lstsq(x[i], lmo[i], rcond=None)[0][1]
        ls = np.linalg.lstsq(x[i], lms[i], rcond=None)[0][1]
        return bo @ Pg, bs @ Pg, lo @ Pg, ls @ Pg

    So, Ss = np.log(obs) @ Pg, np.log(sim) @ Pg
    with np.errstate(invalid='ignore'):
        sd = np.nanstd(So[young], 0, ddof=1)
    X = np.stack([np.ones_like(c['thick']), np.broadcast_to((c['age'] / 10)[:, None], c['thick'].shape),
                  np.broadcast_to((c['sex'] == 2).astype(float)[:, None], c['thick'].shape), c['thick']], -1)
    M = np.isfinite(So).all(-1) & np.isfinite(Ss).all(-1) & np.isfinite(c['thick'])
    Xg = X.copy(); Xg[..., 3] = np.broadcast_to(c['r9_thickness'][:, None], c['thick'].shape)   # global thickness, as E1
    Mc = np.broadcast_to(comp, M.shape) & M                                                    # E1's complete-node rows

    def e23(i):
        bo, bs = batched_slopes(So[i], X[i], M[i]), batched_slopes(Ss[i], X[i], M[i])
        return bo, bs

    e1o, e1s, e1lo, e1ls = e1(allr)
    bo, bs = e23(allr)
    bgo, bgs = batched_slopes(So, Xg, M), batched_slopes(Ss, Xg, M)
    bco, bcs = batched_slopes(So, Xg, Mc), batched_slopes(Ss, Xg, Mc)
    boot = {k: [] for k in ('E1', 'E1log', 'E2', 'E3')}
    for k, i in enumerate(idx):
        a, b, cl, dl = e1(i)
        boot['E1'].append(b / a); boot['E1log'].append(dl / cl)
        o_, s_ = e23(i)
        boot['E2'].append(s_.mean(0) / o_.mean(0)); boot['E3'].append((s_ / sd).mean(0) / (o_ / sd).mean(0))
        if k % 1000 == 0:
            print('ladder boot', k, flush=True)
    boot = {k: np.array(v).reshape(-1, 3) for k, v in boot.items()}

    zo = z2_delta_raw(c, np.log(obs), Pg, allr)
    zs = z2_delta_raw(c, np.log(sim), Pg, allr)
    g = pd.read_csv(PH / 'g_middepth_projection.csv').set_index('pc')
    h = pd.read_csv(HO / 'h_whole_cortex.csv').set_index('pc')
    rows = []
    for j in range(3):
        def add(step, o, s, b=None, note=''):
            rows.append(dict(pc=j + 1, step=step, obs=o, sim=s, ratio_sim_over_obs=s / o,
                             ratio_ci_low=np.nanquantile(b[:, j], .025) if b is not None and len(b) else np.nan,
                             ratio_ci_high=np.nanquantile(b[:, j], .975) if b is not None and len(b) else np.nan, note=note))
        add('E1 whole-cortex mean MD, linear slope, projected (= g)', e1o[j], e1s[j], boot['E1'],
            f"g file ratio {g.loc[j + 1, 'ratio_sim_over_obs']:.4f}")
        add('E1-log node-mean of log MD, linear slope, projected', e1lo[j], e1ls[j], boot['E1log'])
        add('E2-global-comp node slopes, global thickness, E1 complete-node rows', np.nanmean(bco[:, j]), np.nanmean(bcs[:, j]))
        add('E2-global node slopes, global thickness (as E1)', bgo[:, j].mean(), bgs[:, j].mean())
        add('E2 node linear PC slopes, mean over nodes', bo[:, j].mean(), bs[:, j].mean(), boot['E2'])
        add('E3 node linear PC slopes / young SD, mean over nodes', (bo[:, j] / sd[:, j]).mean(), (bs[:, j] / sd[:, j]).mean(), boot['E3'])
        add('Z2 Δ55-75 raw units, mean over nodes', np.nanmean(zo[:, j]), np.nanmean(zs[:, j]))
        add('Z2 Δ55-75 / young SD, mean over nodes (= h)', np.nanmean(zo[:, j] / sd[:, j]), np.nanmean(zs[:, j] / sd[:, j]),
            note=f"h file ratio {h.loc[j + 1, 'ratio_sim_over_obs']:.4f}")
        with np.errstate(divide='ignore', invalid='ignore'):
            rows.append(dict(pc=j + 1, step='E2 median of node ratios (ratio first)', ratio_sim_over_obs=np.nanmedian(bs[:, j] / bo[:, j])))
            rows.append(dict(pc=j + 1, step='Z2 median of node ratios (ratio first)', ratio_sim_over_obs=np.nanmedian(zs[:, j] / zo[:, j])))
    out = pd.DataFrame(rows)
    suffix = '' if n_boot is None else f'_nboot{n_boot}'
    out.to_csv(HO / f'diag_g_vs_h_ladder{suffix}.csv', index=False)
    # node heterogeneity of PC2: share of the summed observed / simulated slope carried by each sulc-free decile of obs slope
    pd.DataFrame({'node_position_in_mask': np.arange(bo.shape[0]), **{f'E2_obs_PC{j+1}': bo[:, j] for j in range(3)},
                  **{f'E2_sim_PC{j+1}': bs[:, j] for j in range(3)}, **{f'Z2_obs_PC{j+1}': zo[:, j] for j in range(3)},
                  **{f'Z2_sim_PC{j+1}': zs[:, j] for j in range(3)}, **{f'young_sd_PC{j+1}': sd[:, j] for j in range(3)}}).to_csv(
        HO / f'diag_node_values{suffix}.csv', index=False)
    print(out.round(4).to_string())


def stage_fallback():
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')[..., DEPTHS]
    young, older = np.flatnonzero(~c['older']), np.flatnonzero(c['older'])
    with np.load(HO / 'point.npz') as z:
        point = z['delta_teq'].astype('f4')
    from analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap import support_flags
    from common import nodes
    flags = support_flags()
    in_mask = nodes().in_mask.to_numpy(bool)
    rows, W, O, S, bad_draw = [], [], [], [], []
    for d in range(N_DRAWS):
        with np.load(HO / f'draw_{d:04d}.npz') as z:
            P, dt, nsd, ndl = z['basis'], z['delta_teq'], int(z['n_sd_fallback']), int(z['n_delta_fallback'])
            dd = dt.astype(float); dd[flags[d]] = np.nan          # support rule, as the h summary
            W.append(np.nanmean(dd, 0)); O.append(z['v2_obs']); S.append(z['v2_sim'])
        bad_draw.append(nsd > 0 or ndl > 0)
        if nsd == 0 and ndl == 0:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([SEED, d]))
        ys = rng.choice(young, len(young), replace=True)
        with np.errstate(invalid='ignore'):
            sd = np.nanstd(ly[ys] @ P, 0, ddof=1)
        sd_bad = ~np.isfinite(sd) | (sd <= 0)
        assert int(sd_bad.sum()) == nsd, (d, int(sd_bad.sum()), nsd)
        for nd, pc in zip(*np.nonzero(sd_bad)):
            rows.append(dict(draw=d, kind='sd', node_position=nd, pc=pc + 1,
                             n_distinct_young_usable=int(np.isfinite(ly[np.unique(ys), nd]).all(-1).sum())))
        if ndl:
            eq = dt == point
            assert int(eq.sum()) >= ndl, (d, int(eq.sum()), ndl)
            for nd, pc in zip(*np.nonzero(eq)):
                rows.append(dict(draw=d, kind='delta', node_position=nd, pc=pc + 1,
                                 n_distinct_young_usable=int(np.isfinite(ly[np.unique(ys), nd]).all(-1).sum())))
    cells = pd.DataFrame(rows)
    cells['in_r9_mask'] = in_mask[cells.node_position]
    cells['support_flagged_in_draw'] = flags[cells.draw, cells.node_position]
    cells['support_flagged_any_draw'] = flags.any(0)[cells.node_position]
    cells.to_csv(HO / 'diag_fallback_cells.csv', index=False)
    W, O, S, bad = np.array(W), np.array(O), np.array(S), np.array(bad_draw)
    out = []
    for label, m in (('all 2,000 draws', np.ones(N_DRAWS, bool)), ('excluding draws with any fallback', ~bad)):
        for j in range(3):
            out.append(dict(draws=label, n_draws=int(m.sum()), pc=j + 1,
                            whole_ci95_low=np.percentile(W[m, j], 2.5), whole_ci95_high=np.percentile(W[m, j], 97.5),
                            ratio_ci95_low=np.percentile(S[m, j] / O[m, j], 2.5), ratio_ci95_high=np.percentile(S[m, j] / O[m, j], 97.5)))
    out = pd.DataFrame(out)
    out.to_csv(HO / 'diag_fallback_ci.csv', index=False)
    print(cells.groupby(['kind', 'pc']).agg(n_cells=('draw', 'size'), n_draws=('draw', 'nunique'), n_nodes=('node_position', 'nunique')))
    print(cells.groupby(['kind', 'node_position'])[['in_r9_mask', 'support_flagged_in_draw', 'support_flagged_any_draw']].mean())
    print('flagged nodes (any draw):', np.flatnonzero(flags.any(0)))
    print(out.round(4).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['ladder', 'fallback'], required=True)
    ap.add_argument('--n-boot', type=int, default=None, help='ladder: number of bootstrap draws (default all 10,000; 0 = point only)')
    a = ap.parse_args()
    stage_ladder(a.n_boot) if a.stage == 'ladder' else stage_fallback()
