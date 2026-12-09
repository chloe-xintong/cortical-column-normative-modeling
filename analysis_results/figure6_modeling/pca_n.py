"""PCA-N: normative models in PCA space (preregistered 2026-12-02).

Basis: 21x21 PCA of young-mean-centred log-MD profiles pooled over nodes (37
young CN), top 3 components; LOO re-estimates node means and basis without the
scored participant. PC scores = projection of uncentred log-MD profiles.

Candidates per PC (intercept + sex + local thickness, centred per node):
  C1  M01u-PCA: slopes and log variance pooled at 5 mm, predictive t
  C2  unpooled, predictive t
  C3  C1 location and scale with a normal predictive
Older CN: T from C1 fitted on all 37 young; Z with the V4-Z selected setting
(Z2: 193 CN, natural spline age, log variance linear in age, V4-Z folds).
"""
import argparse
import hashlib
import json
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from analysis_results.figure6_modeling import task4, v4z
from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
K, SEED, DRAWS = 3, 196, 10_000
OLDER_BANDS = {k: v for k, v in v4z.AGE_BANDS.items() if k != "28-49"}
Z_SETTING = "Z2"                                           # V4-Z decision (outputs/v4z/run_metadata.json)


def pca_basis(centred, k=K):
    flat = centred.reshape(-1, centred.shape[-1])
    flat = flat[np.isfinite(flat).all(1)]
    cov = flat.T @ flat / len(flat)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    for j in range(vecs.shape[1]):
        s = vecs[:, j].sum()
        if abs(s) < 1e-8:
            s = vecs[np.argmax(np.abs(vecs[:, j])), j]
        if s < 0:
            vecs[:, j] *= -1
    return vecs[:, :k], vals / vals.sum()


def node_mean(ly):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(ly, axis=0)


def young_design(c, rows):
    n, nodes = len(rows), c["y"].shape[1]
    female = np.broadcast_to((c["sex"][rows] == 2).astype(float)[:, None], (n, nodes))
    return np.stack([np.ones((n, nodes)), female, c["thick"][rows]], axis=-1)


def score(fit, s, x, normal=False):
    loc, scale2, df = task4.predict_depths(fit, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (s - loc) / np.sqrt(scale2)
        if normal:
            return stat, norm.logpdf(stat) - 0.5 * np.log(scale2), stat
        return base.predictive_z(stat, df), student_t.logpdf(stat, df) - 0.5 * np.log(scale2), stat


def proj_residual(ly, mu, P):
    xc = ly - mu
    r = xc - (xc @ P) @ P.T
    return r ** 2                                          # (..., nodes, 21)


def young_loo(c, ly, young):
    n = len(young)
    shape = (n, ly.shape[1], K)
    out = {k: np.full(shape, np.nan) for k in ("C1_z", "C1_lp", "C1_stat", "C2_z", "C2_lp", "C3_z", "C3_lp")}
    res = np.full((n,) + ly.shape[1:], np.nan)
    x = young_design(c, young)
    for i in range(n):
        tr = np.delete(np.arange(n), i)
        mu = node_mean(ly[young[tr]])
        P, _ = pca_basis(ly[young[tr]] - mu)
        S = ly[young] @ P
        fit = task4.fit_profiles(S[tr], x[tr], "raw", centered=True)
        pooled = task4.pool_with_weights(fit, c["weights"], False, "none")
        out["C1_z"][i], out["C1_lp"][i], out["C1_stat"][i] = score(pooled, S[i:i + 1], x[i:i + 1])
        out["C2_z"][i], out["C2_lp"][i], _ = score(fit, S[i:i + 1], x[i:i + 1])
        out["C3_z"][i], out["C3_lp"][i], _ = score(pooled, S[i:i + 1], x[i:i + 1], normal=True)
        res[i] = proj_residual(ly[young[i]], mu, P)
        print(f"young LOO {i + 1}/{n}", flush=True)
    return out, res


def tails(v):
    v = v[np.isfinite(v)]
    return np.mean(np.abs(v) <= 2), np.mean(v > 2), np.mean(v < -2), len(v)


def calib_row(v, **kw):
    cover, up, lo, nv = tails(v)
    return {**kw, "n_values": nv, "coverage_pm2": cover, "upper_tail": up, "lower_tail": lo,
            "calibrated": bool(v4z.COVER[0] <= cover <= v4z.COVER[1] and v4z.TAIL[0] <= up <= v4z.TAIL[1]
                               and v4z.TAIL[0] <= lo <= v4z.TAIL[1])}


def mll_table(loo):
    common = np.all([np.isfinite(loo[f"{k}_lp"]) for k in ("C1", "C2", "C3")], axis=0)
    per = {k: np.where(common, loo[f"{k}_lp"], 0).sum((1, 2)) / common.sum((1, 2)) for k in ("C1", "C2", "C3")}
    rng = np.random.default_rng(SEED)
    n = len(per["C1"])
    idx = rng.integers(n, size=(DRAWS, n))
    rows = [{"candidate": k, "mll": v.mean(), "n_participants": n} for k, v in per.items()]
    diffs = []
    for k in ("C2", "C3"):
        d = per[k] - per["C1"]
        b = d[idx].mean(1)
        diffs.append({"comparison": f"{k} - C1", "estimate": d.mean(), "ci_low": np.quantile(b, .025),
                      "ci_high": np.quantile(b, .975)})
    diffs = pd.DataFrame(diffs)
    better = diffs[(diffs.ci_low > 0)]
    choice = "C1" if better.empty else better.sort_values("estimate").comparison.iloc[-1].split(" ")[0]
    return pd.DataFrame(rows), diffs, choice


def older_z(c, ly, P):
    fold = v4z.folds(c["age"])
    knots = v4z.spline_knots(c["age"])
    S = ly @ P
    z = np.full(S.shape, np.nan)
    for k in range(v4z.N_FOLDS):
        train = np.flatnonzero(fold != k)                  # Z2: all CN outside the fold
        test = np.flatnonzero((fold == k) & c["older"])
        model = v4z.fit_candidate(S[train], v4z.design(c, train, Z_SETTING, knots), c["age"][train],
                                  c["weights"], hetero=True, scale="raw")
        z[test], _ = v4z.predict(model, S[test], v4z.design(c, test, Z_SETTING, knots), c["age"][test], scale="raw")
        print(f"older Z fold {k}", flush=True)
    return z


def hc3_slope(y, age):
    import statsmodels.api as sm
    fit = sm.OLS(y, sm.add_constant(age / 10)).fit(cov_type="HC3")
    ci = fit.conf_int()[1]
    return {"slope_per_decade": fit.params[1], "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues[1], "n": len(y)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    out = ROOT / ("pca_n_smoke" if smoke else "pca_n")
    out.mkdir(parents=True, exist_ok=True)
    decision = json.loads((ROOT / "v4z/run_metadata.json").read_text())["decision"]["selected"]
    if decision != Z_SETTING:
        raise ValueError(f"V4-Z selected {decision}, code assumes {Z_SETTING}")
    c = v4z.cohort(smoke)
    ly = task4.transform_profiles(c["y"], "log")
    young, older = np.flatnonzero(~c["older"]), np.flatnonzero(c["older"])
    bands_old = np.array([v4z.age_band(a) for a in c["age"][older]])

    mu37 = node_mean(ly[young])
    P37, frac = pca_basis(ly[young] - mu37)
    pd.DataFrame(P37, columns=[f"PC{j + 1}" for j in range(K)]).assign(depth_index=range(21)).to_csv(
        out / "basis_loadings.csv", index=False)
    var = pd.DataFrame({"component": np.arange(1, 22), "variance_fraction": frac,
                        "cumulative": np.cumsum(frac)})
    var.to_csv(out / "variance_explained.csv", index=False)

    loo, res_young = young_loo(c, ly, young)
    mll, diffs, choice = mll_table(loo)
    mll.to_csv(out / "young_loo_mll.csv", index=False)
    diffs.to_csv(out / "young_loo_mll_differences.csv", index=False)
    cal = [calib_row(loo[f"{k}_z"][..., j], candidate=k, pc=j + 1) for k in ("C1", "C2", "C3") for j in range(K)]
    pd.DataFrame(cal).to_csv(out / "young_loo_calibration_by_pc.csv", index=False)

    st = loo["C1_stat"]
    corr = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        x, y = st[..., a], st[..., b]
        m = np.isfinite(x) & np.isfinite(y)
        with np.errstate(invalid="ignore", divide="ignore"):
            xm = np.where(m, x - np.where(m, x, 0).sum(0) / m.sum(0), 0)
            ym = np.where(m, y - np.where(m, y, 0).sum(0) / m.sum(0), 0)
            r = (xm * ym).sum(0) / np.sqrt((xm ** 2).sum(0) * (ym ** 2).sum(0))
        r = r[np.isfinite(r) & (m.sum(0) >= 10)]
        corr.append({"pair": f"PC{a + 1}-PC{b + 1}", "median": np.median(r), "q25": np.quantile(r, .25),
                     "q75": np.quantile(r, .75), "min": r.min(), "max": r.max(), "n_nodes": len(r)})
    pd.DataFrame(corr).to_csv(out / "young_residual_correlation.csv", index=False)

    # Older CN: T from all-37 C1
    S = ly @ P37
    xy = young_design(c, young)
    fit = task4.pool_with_weights(task4.fit_profiles(S[young], xy, "raw", centered=True), c["weights"], False, "none")
    t_old, _, _ = score(fit, S[older], young_design(c, older))
    trows = []
    for ab in OLDER_BANDS:
        sel = bands_old == ab
        for j in range(K):
            v = t_old[sel][..., j]
            trows.append({"age_band": ab, "pc": j + 1, "n_participants": int(sel.sum()), "t_mean": np.nanmean(v),
                          "t_sd": np.nanstd(v, ddof=1), **{k: val for k, val in zip(
                              ("coverage_pm2", "upper_tail", "lower_tail", "n_values"), tails(v))}})
    pd.DataFrame(trows).to_csv(out / "older_t_by_ageband_pc.csv", index=False)

    z = older_z(c, ly, P37)
    zrows = [calib_row(z[older][bands_old == ab][..., j], age_band=ab, pc=j + 1,
                       n_participants=int((bands_old == ab).sum())) for ab in OLDER_BANDS for j in range(K)]
    pd.DataFrame(zrows).to_csv(out / "older_z_calibration_by_ageband_pc.csv", index=False)

    # Projection residuals
    res_old = proj_residual(ly[older], mu37, P37)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ry = np.nanmean(res_young.sum(-1), axis=1)
        ro = np.nanmean(res_old.sum(-1), axis=1)
        node_map = np.nanmean(res_old.sum(-1), axis=0)
        depth_young = np.nanmean(res_young, axis=(0, 1))
        depth_old = np.nanmean(res_old, axis=(0, 1))
    q = [0, .1, .25, .5, .75, .9, 1]
    pd.DataFrame({"group": ["young_loo"] * len(q) + ["older_cn"] * len(q) + ["node_map_older"] * len(q),
                  "quantile": q * 3, "value": np.r_[np.nanquantile(ry, q), np.nanquantile(ro, q),
                                                     np.nanquantile(node_map, q)]}).to_csv(
        out / "projection_residual_distribution.csv", index=False)
    pd.DataFrame({"depth_index": range(21), "young_loo_mean_sq": depth_young, "older_mean_sq": depth_old}).to_csv(
        out / "projection_residual_by_depth.csv", index=False)
    pd.DataFrame([hc3_slope(ro, c["age"][older])]).to_csv(out / "projection_residual_age_slope_older.csv", index=False)
    pd.DataFrame({"node": np.arange(len(node_map)), "older_mean_residual": node_map}).to_csv(
        out / "projection_residual_node_map.csv", index=False)

    for f in sorted(out.glob("*.csv")):
        print("==", f.name), print(pd.read_csv(f).round(5).head(30).to_string())
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "config_sha256": hashlib.sha256(json.dumps([K, SEED, DRAWS, Z_SETTING, v4z.BANDWIDTH]).encode()).hexdigest(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode,
        "n_young": int(len(young)), "n_older": int(len(older)), "variance_fraction_top3": float(frac[:K].sum()),
        "mll_choice": choice, "z_setting": Z_SETTING, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
