"""V2 analysis: observed vs simulated age effects (rules: PREREGISTRATION 5.1; V2 records 2026-12-05/06, a, b, c).

Stage `reproduce` (observed only, no simulated data read): the functions below, run on observed data with the
original node sets, must reproduce
  - R9 whole-cortex fits (outputs/depth_contrast_r9/whole_cortex_fits.csv; 4,517 nodes),
  - PCA-N basis, older-CN band T means and projection-residual age slope (outputs/pca_n/*; 4,687 nodes),
  - A8 T-equivalent whole-cortex trajectory (normative_pcan/aging_T/a8_whole_cortex_trajectory_Teq_point.csv; 4,687).
Stage `compare` (requires reproduce passed): all outcomes on the 4,517-node mask, observed and simulated with a common
missing-sample mask per condition.

Outcomes (β per decade unless stated):
  R9: whole-cortex depth contrast C, models A/B x original/shifted bands; DK regions (>= 5 nodes): point estimates.
  PCA-N (preregistered): older-CN mean T by age band for PC1-3 (scored against the dataset's own young-CN C1 fit,
      i.e. the identical pipeline), reported side by side; the scalar used for β is the OLS slope on age/10 of each older
      participant's node-mean T (operationalization of "change of band T means with age", fixed here before any
      comparison was computed). Projection residual: HC3 slope in older CN, as pca_n.hc3_slope.
  A8 (additional): Δ(55→75) of the whole-cortex T-equivalent trajectory (Z2 model), simulated scores standardized
      with the OBSERVED young mean/SD (amendment 2026-12-06, section 2); point estimates only.
Bootstrap: 10,000 participant draws (seed 1969, as R9); the SAME indices are applied to observed and simulated data
in each draw; per-participant summaries (C, R, node-mean T, residual) are fixed at full-sample values and only the
age regressions are refit (basis and young reference held fixed). Older-only outcomes use the older members of each
draw. Ratio β_obs/β_sim per draw, percentile 95% CI (descriptive). Decision rule (preregistered): CI(β_obs) overlaps
CI(β_sim) -> consistent with partial volume; otherwise β_obs larger -> exceeds partial volume alone.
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
from common import FM, OUT, REPO, cohort, git_hash, nodes, sha256  # noqa: E402
from simulate import conditions  # noqa: E402

R9OUT = FM / 'outputs/depth_contrast_r9'
PCAN = FM / 'outputs/pca_n'
A8 = REPO / 'analysis_results/normative_pcan/aging_T'
DROP6 = ['D0360', 'D0113', 'D0236', 'D0417', 'D0228', 'D0100']
DRAWS, SEED = 10_000, 1969
BANDS = {'original': (r9.OUTER, r9.INNER), 'shifted': (r9.OUTER_SHIFT, r9.INNER_SHIFT)}


def subset(c, keep_nodes=None, keep_people=None):
    d = dict(c)
    if keep_nodes is not None:
        d['y'], d['thick'] = d['y'][:, keep_nodes], d['thick'][:, keep_nodes]
        d['weights'] = d['weights'][np.ix_(keep_nodes, keep_nodes)]
    if keep_people is not None:
        for k in ('ids', 'y', 'sex', 'thick', 'age', 'older', 'r9_thickness'):
            if k in d:
                d[k] = d[k][keep_people]
    return d


# ------------------------------------------------------------ per-dataset summaries
def r9_values(y, label=None, labels=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        p = np.where(np.isfinite(y).all(-1, keepdims=True), y, np.nan)
        out = {}
        for b, (oi, ii) in BANDS.items():
            o, i, r = r9.contrast(p, oi, ii)
            if label is not None:
                sel = labels == label
                o, i, r = o[:, sel], i[:, sel], r[:, sel]
            out[b] = (np.nanmean(o, 1) - np.nanmean(i, 1)) * r9.UNIT, np.nanmean(r, 1) * r9.UNIT
    return out


def r9_designs(c, vals):
    f0 = pd.DataFrame({'age_decade': c['age'] / 10, 'sex': c['sex'], 'thickness': c['r9_thickness']})
    res = {}
    for b, (C, R) in vals.items():
        f = f0.assign(C=C, R=R)
        for m in ('A', 'B'):
            res[f'R9_{m}_{b}'] = (r9.design(f, m).to_numpy(), C)
    return res


def pcan_values(c, P):
    ly = task4.transform_profiles(c['y'], 'log')
    young, older = np.flatnonzero(~c['older']), np.flatnonzero(c['older'])
    S = ly @ P
    fit = task4.pool_with_weights(task4.fit_profiles(S[young], pca_n.young_design(c, young), 'raw', centered=True),
                                  c['weights'], False, 'none')
    t_old, _, _ = pca_n.score(fit, S[older], pca_n.young_design(c, older))
    res = pca_n.proj_residual(ly[older], pca_n.node_mean(ly[young]), P)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        tmean = np.nanmean(t_old, axis=1)                                  # older x 3
        ro = np.nanmean(res.sum(-1), axis=1)
    bands = np.array([v4z.age_band(a) for a in c['age'][older]])
    band_t = {(ab, j + 1): float(np.nanmean(t_old[bands == ab][..., j])) for ab in pca_n.OLDER_BANDS for j in range(3)}
    return tmean, ro, band_t


def a8_teq(c, ref=None):
    """Whole-cortex T-equivalent trajectory; ref = (young mean, young SD) of observed scores, else own young."""
    ly = task4.transform_profiles(c['y'], 'log')
    young = ~c['older']
    Pobs = c['P_a8']
    scores = ly @ Pobs
    knots = v4z.spline_knots(c['age'])
    model = v4z.fit_candidate(scores, v4z.design(c, np.arange(len(c['ids'])), 'Z2', knots), c['age'], c['weights'],
                              hetero=True, scale='raw')
    with np.errstate(invalid='ignore'):
        thick = np.nanmean(c['thick'], axis=0)
        m, sd = (np.nanmean(scores[young], 0), np.nanstd(scores[young], 0, ddof=1)) if ref is None else ref
    grid = np.unique(np.r_[np.linspace(c['age'].min(), c['age'].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(model['fit'], fixed_design(grid, thick, knots))
    with np.errstate(invalid='ignore'):
        teq = np.nanmean((means - m[None]) / sd[None], axis=1)
    return grid, teq, (m, sd)


def bases(c_full):
    """PCA-N basis (as pca_n.main) and A8 basis (PC2 flipped, as run_a8_teq_point) from observed 4,687-node data."""
    ly = task4.transform_profiles(c_full['y'], 'log')
    young = ~c_full['older']
    P, _ = pca_n.pca_basis(ly[young] - pca_n.node_mean(ly[young]))
    Pa = P.copy()
    assert Pa[:7, 1].mean() < Pa[14:, 1].mean()
    Pa[:, 1] *= -1
    return P, Pa


def load_c():
    c = v4z.cohort(False)
    roster = cohort()
    assert np.array_equal(c['ids'], roster.subject_id.to_numpy())
    pv = pd.read_csv(R9OUT / 'participant_values.csv', dtype={'subject_id': str}).set_index('subject_id')
    c['r9_thickness'] = pv.loc[c['ids'], 'thickness'].to_numpy(float)
    return c


# ------------------------------------------------------------ stage: reproduce
def reproduce():
    c = load_c()
    nd = nodes()
    keep = nd.in_mask.to_numpy(bool)
    checks = {}
    # R9 (4,517 nodes)
    c5 = subset(c, keep)
    fits = r9_designs(c5, r9_values(c5['y']))
    saved = pd.read_csv(R9OUT / 'whole_cortex_fits.csv')
    for r in saved.itertuples():
        x, y = fits[f'R9_{r.model}_{r.boundary}']
        checks[f'R9_{r.model}_{r.boundary}'] = abs(r9.beta_age(y, x) - r.beta) / abs(r.beta)
    # PCA-N (4,687 nodes)
    P, Pa = bases(c)
    lo = pd.read_csv(PCAN / 'basis_loadings.csv')[['PC1', 'PC2', 'PC3']].to_numpy()
    checks['pcan_basis'] = float(np.abs(lo - P).max())
    tmean, ro, band_t = pcan_values(c, P)
    st = pd.read_csv(PCAN / 'older_t_by_ageband_pc.csv')
    checks['pcan_band_t'] = float(max(abs(band_t[(r.age_band, r.pc)] - r.t_mean) for r in st.itertuples()))
    sl = pd.read_csv(PCAN / 'projection_residual_age_slope_older.csv').slope_per_decade.iloc[0]
    checks['pcan_residual_slope'] = abs(pca_n.hc3_slope(ro, c['age'][c['older']])['slope_per_decade'] - sl) / abs(sl)
    # A8 (4,687 nodes)
    c['P_a8'] = Pa
    grid, teq, _ = a8_teq(c)
    ref = pd.read_csv(A8 / 'a8_whole_cortex_trajectory_Teq_point.csv')
    checks['a8_teq'] = float(np.abs(ref[['PC1', 'PC2', 'PC3']].to_numpy() - teq).max())
    tol = {'pcan_basis': 1e-10, 'pcan_band_t': 1e-8, 'a8_teq': 1e-6}
    passed = all(v < tol.get(k, 1e-8) for k, v in checks.items())
    (OUT / 'reproduce_observed.json').write_text(json.dumps({'checks': checks, 'passed': passed, 'git_hash': git_hash(),
                                                            'source_sha256': sha256(__file__)}, indent=1))
    print(json.dumps(checks, indent=1), 'passed', passed)


# ------------------------------------------------------------ stage: compare
def load_sim(ids, name, keep):
    out = np.empty((len(ids), int(keep.sum()), 21))
    for i, s in enumerate(ids):
        with np.load(OUT / 'subjects' / s / f'{s}_formal.npz') as z:
            out[i] = z[name][keep]
    return out


def outcomes(c, P):
    """Scalar-outcome design/response pairs for bootstrap + descriptive extras."""
    pairs = r9_designs(c, r9_values(c['y']))
    tmean, ro, band_t = pcan_values(c, P)
    a = c['age'][c['older']] / 10
    xo = np.column_stack([np.ones(len(a)), a])
    for j in range(3):
        pairs[f'PCAN_T_PC{j + 1}'] = ('older', xo, tmean[:, j])
    pairs['PCAN_proj_residual'] = ('older', xo, ro)
    return pairs, band_t


def fit_beta(x, y):
    ok = np.isfinite(y)
    return r9.beta_age(y[ok], x[ok])


def boot_pairs(po, ps, older, n, seed):
    idx = np.random.default_rng(seed).integers(n, size=(DRAWS, n))
    opos = np.cumsum(older) - 1                                           # row in older-only arrays
    res = {k: np.full((DRAWS, 2), np.nan) for k in po}
    for d in range(DRAWS):
        i = idx[d]
        io = opos[i[older[i]]]
        for k in po:
            for j, pr in enumerate((po[k], ps[k])):
                if isinstance(pr[0], str):
                    res[k][d, j] = fit_beta(pr[1][io], pr[2][io])
                else:
                    res[k][d, j] = fit_beta(pr[0][i], pr[1][i])
    return res


def compare():
    rep = json.loads((OUT / 'reproduce_observed.json').read_text())
    assert rep['passed'], 'observed values not reproduced'
    c = load_c()
    nd = nodes()
    keep = nd.in_mask.to_numpy(bool)
    P, Pa = bases(c)
    c5 = subset(c, keep)
    c5['P_a8'] = Pa
    _, _, ref_obs = a8_teq(c5)
    labels = nd.template_label_name.to_numpy()[keep]
    regions = pd.read_csv(R9OUT / 'region_list.csv')
    regions = regions[regions.analysed].template_label_name.tolist()
    runs = [(cd['name'], None) for cd in conditions('formal')]
    runs += [(cd['name'], 'excl6') for cd in conditions('formal') if cd['version'] == 'B']
    rows, bands, regrows, a8rows = [], [], [], []
    for name, variant in runs:
        sim = load_sim(c5['ids'], name, keep)
        obs = c5['y'].astype(float).copy()
        miss = ~np.isfinite(sim) | ~np.isfinite(obs)
        sim[miss], obs[miss] = np.nan, np.nan
        people = ~np.isin(c5['ids'], DROP6) if variant == 'excl6' else np.ones(len(c5['ids']), bool)
        co = subset(dict(c5, y=obs), keep_people=people)
        cs = subset(dict(c5, y=sim), keep_people=people)
        po, band_o = outcomes(co, P)
        ps, band_s = outcomes(cs, P)
        boot = boot_pairs(po, ps, co['older'], len(co['ids']), SEED)
        tag = name if variant is None else f'{name}_{variant}'
        for k in po:
            bo = fit_beta(*po[k][1:]) if isinstance(po[k][0], str) else fit_beta(*po[k])
            bs = fit_beta(*ps[k][1:]) if isinstance(ps[k][0], str) else fit_beta(*ps[k])
            b = boot[k]
            ci_o, ci_s = np.quantile(b[:, 0], [.025, .975]), np.quantile(b[:, 1], [.025, .975])
            ratio = b[:, 0] / b[:, 1]
            overlap = ci_o[0] <= ci_s[1] and ci_s[0] <= ci_o[1]
            rows.append(dict(condition=tag, outcome=k, n=int(people.sum()), beta_obs=bo, obs_ci_low=ci_o[0], obs_ci_high=ci_o[1],
                             beta_sim=bs, sim_ci_low=ci_s[0], sim_ci_high=ci_s[1], ratio_obs_over_sim=bo / bs,
                             ratio_ci_low=np.nanquantile(ratio, .025), ratio_ci_high=np.nanquantile(ratio, .975),
                             ci_overlap=bool(overlap),
                             preregistered_wording=('consistent with the magnitude explainable by partial volume' if overlap
                                                    else 'exceeds what partial volume alone can explain' if bo > bs
                                                    else 'observed smaller than simulated (CIs do not overlap)')))
        for (ab, pc), v in band_o.items():
            bands.append(dict(condition=tag, age_band=ab, pc=pc, t_mean_obs=v, t_mean_sim=band_s[(ab, pc)]))
        if variant is None:
            for reg in regions:
                vo = r9_designs(co, r9_values(co['y'], reg, labels))
                vs = r9_designs(cs, r9_values(cs['y'], reg, labels))
                for k in vo:
                    regrows.append(dict(condition=tag, region=reg, outcome=k, beta_obs=fit_beta(*vo[k]), beta_sim=fit_beta(*vs[k])))
            for lab, cc, ref in (('obs', dict(co, P_a8=Pa), None), ('sim', dict(cs, P_a8=Pa), ref_obs)):
                grid, teq, _ = a8_teq(cc, ref if lab == 'sim' else None)
                i55, i75 = int(np.flatnonzero(grid == 55)[0]), int(np.flatnonzero(grid == 75)[0])
                for j in range(3):
                    a8rows.append(dict(condition=tag, data=lab, pc=j + 1, delta_teq_55_75=teq[i75, j] - teq[i55, j]))
        print(tag, 'done', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'comparison_whole_cortex.csv', index=False)
    pd.DataFrame(bands).to_csv(OUT / 'pcan_band_t_means.csv', index=False)
    pd.DataFrame(regrows).to_csv(OUT / 'r9_dk_regions.csv', index=False)
    pd.DataFrame(a8rows).to_csv(OUT / 'a8_delta_55_75.csv', index=False)
    (OUT / 'compare_metadata.json').write_text(json.dumps({'draws': DRAWS, 'seed': SEED, 'excl6': DROP6,
        'git_hash': git_hash(), 'source_sha256': sha256(__file__)}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['reproduce', 'compare'], required=True)
    a = ap.parse_args()
    reproduce() if a.stage == 'reproduce' else compare()
