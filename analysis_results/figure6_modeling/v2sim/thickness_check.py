"""V2_POSTHOC addendum 3c: thickness-covariate check of the R9 depth contrast (models A, B) and the depth-wise slopes.
Five settings: WC-global (reproduces existing), WC-none, Node-global, Node-local, Node-none. Diagnostic only.

--n-boot 0 : point estimates only;  default 2,000 participant-bootstrap draws (seed 1969), paired obs/sim.
Outputs: outputs/v2_simulation/posthoc/thickness_check/thickness_check{_point}.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9  # noqa: E402
from posthoc import PH, data  # noqa: E402

OUT = PH / 'thickness_check'
SEED, N_BOOT = 1969, 2000
SETTINGS = ['WC-global', 'WC-none', 'Node-global', 'Node-local', 'Node-none']
OUTCOMES = ['R9_A', 'R9_B'] + [f'depth_{k:02d}' for k in range(21)]


def prepare(c, y):
    """Per participant x node: contrast C, ribbon mean R, depth MD (all x UNIT); rows where all 21 depths and
    local thickness are finite (same rows for every setting)."""
    T = c['thick']
    M = np.isfinite(y).all(-1) & np.isfinite(T)
    yy = np.where(M[..., None], y, np.nan)
    o, i, R = r9.contrast(yy, r9.OUTER, r9.INNER)
    C = (o - i) * r9.UNIT
    return dict(C=C, R=R * r9.UNIT, D=yy * r9.UNIT, M=M)


def wls_age(X, Y, W):
    """Per-node weighted OLS; X (p, N, k), Y (p, N, j), W (p, N) -> age coefficient (column 1), (N, j)."""
    X0, Y0 = np.nan_to_num(X), np.nan_to_num(Y)
    xtx = np.einsum('pnk,pnl,pn->nkl', X0, X0, W)
    xty = np.einsum('pnk,pnj,pn->nkj', X0, Y0, W)
    return np.linalg.solve(xtx, xty)[:, 1, :]


def slopes(c, v, w):
    """Age/10 slopes for all outcomes under all settings; w = participant weights (bootstrap counts)."""
    n, N = v['M'].shape
    one = np.ones((n, N))
    age = np.broadcast_to(c['age'][:, None] / 10, (n, N))
    fem = np.broadcast_to((c['sex'] == 2).astype(float)[:, None], (n, N))
    glob = np.broadcast_to(c['r9_thickness'][:, None], (n, N))
    loc = c['thick']
    W = w[:, None] * v['M']
    Yd = np.concatenate([v['C'][..., None], v['D']], -1)                     # contrast (A) + 21 depths
    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        # whole-cortex (participant-level) outcomes: means over the participant's usable nodes
        Cw, Rw = np.nanmean(v['C'], 1), np.nanmean(v['R'], 1)
        Dw = np.nanmean(v['D'], 1)
    for s, th in (('WC-global', c['r9_thickness']), ('WC-none', None)):
        base = [np.ones(n), c['age'] / 10, (c['sex'] == 2).astype(float)] + ([th] if th is not None else [])
        for name, extra, ys in (('A', [], np.column_stack([Cw, Dw])), ('B', [Rw], Cw[:, None])):
            X = np.column_stack(base + extra)
            sw = np.sqrt(w)
            b = np.linalg.lstsq(X * sw[:, None], ys * sw[:, None], rcond=None)[0][1]
            if name == 'A':
                res[(s, 'R9_A')] = b[0]
                for k in range(21):
                    res[(s, f'depth_{k:02d}')] = b[k + 1]
            else:
                res[(s, 'R9_B')] = b[0]
    for s, th in (('Node-global', glob), ('Node-local', loc), ('Node-none', None)):
        cols = [one, age, fem] + ([th] if th is not None else [])
        bA = wls_age(np.stack(cols, -1), Yd, W)                              # (N, 22)
        bB = wls_age(np.stack(cols + [v['R']], -1), v['C'][..., None], W)    # (N, 1)
        res[(s, 'R9_A')] = bA[:, 0].mean()
        res[(s, 'R9_B')] = bB[:, 0].mean()
        for k in range(21):
            res[(s, f'depth_{k:02d}')] = bA[:, k + 1].mean()
    return res


def main(n_boot):
    OUT.mkdir(parents=True, exist_ok=True)
    c, keep, _, obs, sim = data()
    vo, vs = prepare(c, obs), prepare(c, sim)
    n = len(c['ids'])
    po, ps = slopes(c, vo, np.ones(n)), slopes(c, vs, np.ones(n))
    # reproduction checks against the existing (global-thickness, whole-cortex) results
    cw = pd.read_csv(PH.parent / 'comparison_whole_cortex.csv').query("condition == 'A_primary_ventricle_median_primary_md'").set_index('outcome')
    a = pd.read_csv(PH / 'a_depthwise_age_slopes.csv')
    checks = {'R9_A obs': (po[('WC-global', 'R9_A')], cw.loc['R9_A_original', 'beta_obs']),
              'R9_A sim': (ps[('WC-global', 'R9_A')], cw.loc['R9_A_original', 'beta_sim']),
              'R9_B obs': (po[('WC-global', 'R9_B')], cw.loc['R9_B_original', 'beta_obs']),
              'R9_B sim': (ps[('WC-global', 'R9_B')], cw.loc['R9_B_original', 'beta_sim']),
              'depth obs max|diff|': (np.array([po[('WC-global', f'depth_{k:02d}')] for k in range(21)]), a.beta_obs.to_numpy()),
              'depth sim max|diff|': (np.array([ps[('WC-global', f'depth_{k:02d}')] for k in range(21)]), a.beta_sim.to_numpy())}
    for k, (x, ref) in checks.items():
        print('check', k, np.max(np.abs(np.asarray(x) - np.asarray(ref))), flush=True)
    boot = []
    if n_boot:
        idx = np.random.default_rng(SEED).integers(n, size=(n_boot, n))
        for d, i in enumerate(idx):
            w = np.bincount(i, minlength=n).astype(float)
            boot.append((slopes(c, vo, w), slopes(c, vs, w)))
            if d % 100 == 0:
                print('boot', d, flush=True)
    rows = []
    for s in SETTINGS:
        for oc in OUTCOMES:
            key = (s, oc)
            r = dict(setting=s, outcome=oc, beta_obs=po[key], beta_sim=ps[key], ratio_sim_over_obs=ps[key] / po[key])
            if boot:
                bo = np.array([b[0][key] for b in boot]); bs = np.array([b[1][key] for b in boot])
                r.update(obs_ci_low=np.quantile(bo, .025), obs_ci_high=np.quantile(bo, .975),
                         sim_ci_low=np.quantile(bs, .025), sim_ci_high=np.quantile(bs, .975),
                         ratio_ci_low=np.quantile(bs / bo, .025), ratio_ci_high=np.quantile(bs / bo, .975))
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / ('thickness_check.csv' if boot else 'thickness_check_point.csv'), index=False)
    print(t[t.outcome.str.startswith('R9')].round(5).to_string())
    print(t[t.outcome.str.startswith('depth')].pivot(index='outcome', columns='setting', values='ratio_sim_over_obs')[SETTINGS].round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    main(ap.parse_args().n_boot)
