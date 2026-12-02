"""V4-Z: Z-layer candidate models (preregistered 2026-12-02, see PREREGISTRATION.md).

Z0  156 older CN, log MD ~ sex + thickness + age, constant variance (existing model)
Z1  as Z0, log variance linear in age
Z2  193 CN (28-78), log MD ~ sex + thickness + natural spline(age, df = 2), log variance linear in age

Common: centred per-position OLS, local intercept, slopes and log variance pooled
with the 5 mm geodesic kernel, predictive t. Shared age-stratified 5-fold OOF.

  --fold k     fit the three candidates on fold k and save test-row z and log densities
  --summarize  MLL comparison (paired bootstrap) and age-band calibration tables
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
from scipy.special import polygamma
from scipy.stats import t as student_t

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.task6 import load
from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
BANDWIDTH, N_FOLDS, SEED, DRAWS = 5.0, 5, 196, 10_000
AGE_BANDS = {"28-49": (28, 49), "50-59": (50, 59), "60-69": (60, 69), "70-78": (70, 78)}
DEPTH_BANDS = base.DEPTH_BANDS
COVER, TAIL = (0.935, 0.970), (0.010, 0.040)
CANDIDATES = ("Z0", "Z1", "Z2")


# ------------------------------------------------------------------ data
def age_band(a):
    return next(k for k, (lo, hi) in AGE_BANDS.items() if lo <= a <= hi)


def cohort(smoke):
    data = load(smoke)
    young, *_ = warped_delta.inputs()
    young = young.set_index("subject_id").loc[data["young_ids"]]
    cn = data["cn"]
    tg = data["targets"][cn]
    y = np.concatenate([data["young_y"], data["y"][cn]])
    sex = np.r_[young.SUBJECT_SEX.to_numpy(float), tg.SUBJECT_SEX.to_numpy(float)]
    thick = np.concatenate([data["young_x"][..., 2], data["x_z"][cn][..., 3]])
    age = np.r_[young.actual_age.to_numpy(float), tg.actual_age.to_numpy(float)]
    ids = np.r_[data["young_ids"], tg.subject_id.to_numpy(str)]
    older = np.r_[np.zeros(len(young), bool), np.ones(len(tg), bool)]
    if not smoke and (len(ids) != 193 or older.sum() != 156):
        raise ValueError("Expected 37 young + 156 older CN")
    weights = task4.kernel_weights(data["graph"], BANDWIDTH, data["nodes"])[:, data["nodes"]]
    return dict(ids=ids, y=y, sex=sex, thick=thick, age=age, older=older, weights=weights,
                paths=data["paths"])


def folds(age, seed=SEED):
    rng = np.random.default_rng(seed)
    out = np.full(len(age), -1)
    bands = np.array([age_band(a) for a in age])
    for b in AGE_BANDS:
        idx = rng.permutation(np.flatnonzero(bands == b))
        out[idx] = np.arange(len(idx)) % N_FOLDS
    return out


def spline_knots(age):
    a = age / 10
    return np.array([a.min(), np.median(a), a.max()])


def natural_spline(age, knots):
    """Natural cubic spline, df = 2 (ESL 5.2.1 basis): x and d1 - d2."""
    x = age / 10
    k1, k2, k3 = knots
    d = lambda k: (np.clip(x - k, 0, None) ** 3 - np.clip(x - k3, 0, None) ** 3) / (k3 - k)
    return np.column_stack([x, d(k1) - d(k2)])


def design(c, rows, candidate, knots):
    n, nodes = len(rows), c["y"].shape[1]
    one = np.ones((n, 1))
    female = (c["sex"][rows] == 2).astype(float)[:, None]
    if candidate == "Z2":
        age_cols = natural_spline(c["age"][rows], knots)
    else:
        age_cols = ((c["age"][rows] - 60) / 10)[:, None]
    fixed = np.concatenate([one, age_cols, female], axis=1)
    x = np.concatenate([np.broadcast_to(fixed[:, None], (n, nodes, fixed.shape[1])),
                        c["thick"][rows][..., None]], axis=-1)
    return x.astype(float)


# ------------------------------------------------------------------ model
def fit_candidate(y, x, age, weights, hetero, scale="log"):
    """Pooled mean fit plus (optionally) a pooled log-variance age slope."""
    fit = task4.fit_profiles(y, x, scale, centered=True)
    pooled = task4.pool_with_weights(fit, weights, False, "none")
    ly = task4.transform_profiles(y, scale)
    xc = x[:, :, None, :] - fit.center[None]
    resid = ly - np.einsum("snkp,nkp->snk", xc, fit.beta)
    m = np.isfinite(resid)
    a = np.broadcast_to((age / 10)[:, None, None], resid.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        abar = np.where(m, a, 0).sum(0) / m.sum(0)
        ac = np.where(m, a - abar, 0.)
        sxx = (ac ** 2).sum(0)
        gamma = np.zeros_like(abar)
        if hetero:
            lr2 = np.log(np.maximum(np.where(m, resid, 1.) ** 2, 1e-300))
            local = (ac * np.where(m, lr2, 0.)).sum(0) / sxx
            prec = sxx / (np.pi ** 2 / 2)
            gamma = task4.precision_weighted(weights, np.where(np.isfinite(fit.variance), local, np.nan), prec)
            gamma = np.where(np.isfinite(gamma), gamma, 0.)
        s0 = (np.where(m, resid, 0.) ** 2 * np.exp(-gamma * ac)).sum(0) / fit.df
        precision = 1 / polygamma(1, fit.df / 2)
        s0p = np.exp(task4.precision_weighted(weights, np.log(s0), precision))
    s0p = np.where(np.isfinite(fit.variance), s0p, np.nan)
    from dataclasses import replace
    return {"fit": replace(pooled, variance=s0p), "gamma": gamma, "abar": abar,
            "pooled_reference": pooled}


def predict(model, y, x, age, scale="log"):
    loc, scale2, df = task4.predict_depths(model["fit"], x)
    scale2 = scale2 * np.exp(model["gamma"][None] * ((age / 10)[:, None, None] - model["abar"][None]))
    ly = task4.transform_profiles(y, scale)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (ly - loc) / np.sqrt(scale2)
        z = base.predictive_z(stat, df)
        logpdf = student_t.logpdf(stat, df) - 0.5 * np.log(scale2) - (ly if scale == "log" else 0)
    return z, logpdf


def run_fold(c, k, out, fold):
    knots = spline_knots(c["age"])
    test = np.flatnonzero(fold == k)
    result = {"test": test}
    for cand in CANDIDATES:
        train = np.flatnonzero((fold != k) & (c["older"] | (cand == "Z2")))
        rows = test if cand == "Z2" else test[c["older"][test]]
        model = fit_candidate(c["y"][train], design(c, train, cand, knots), c["age"][train],
                              c["weights"], hetero=cand != "Z0")
        z, lp = predict(model, c["y"][rows], design(c, rows, cand, knots), c["age"][rows])
        if cand == "Z0":                                    # identity with the existing estimator
            ref = task4.predict_depths(model["pooled_reference"], design(c, rows, cand, knots))[1]
            new = task4.predict_depths(model["fit"], design(c, rows, cand, knots))[1]
            ok = np.isfinite(ref)
            result["Z0_max_rel_scale_diff"] = float(np.max(np.abs(new[ok] / ref[ok] - 1)))
        result[f"{cand}_rows"] = rows
        result[f"{cand}_z"] = z.astype(np.float32)
        result[f"{cand}_logpdf"] = lp.astype(np.float32)
        result[f"{cand}_gamma_median"] = float(np.nanmedian(model["gamma"]))
        result[f"{cand}_n_train"] = len(train)
    np.savez_compressed(out / "folds" / f"fold{k}.npz", **result)
    return result


# ------------------------------------------------------------------ summary
def gather(c, out):
    n = len(c["ids"])
    z = {k: np.full(c["y"].shape, np.nan, np.float32) for k in CANDIDATES}
    lp = {k: np.full(c["y"].shape, np.nan, np.float32) for k in CANDIDATES}
    meta = {}
    for k in range(N_FOLDS):
        with np.load(out / "folds" / f"fold{k}.npz") as d:
            for cand in CANDIDATES:
                r = d[f"{cand}_rows"]
                z[cand][r], lp[cand][r] = d[f"{cand}_z"], d[f"{cand}_logpdf"]
                meta[f"fold{k}_{cand}_gamma_median"] = float(d[f"{cand}_gamma_median"])
                meta[f"fold{k}_{cand}_n_train"] = int(d[f"{cand}_n_train"])
            meta[f"fold{k}_Z0_max_rel_scale_diff"] = float(d["Z0_max_rel_scale_diff"])
    return z, lp, meta


def calibration(z, c):
    rows = []
    bands = np.array([age_band(a) for a in c["age"]])
    for cand in CANDIDATES:
        for ab in AGE_BANDS:
            if ab == "28-49" and cand != "Z2":
                continue
            sel = bands == ab
            for db, d in DEPTH_BANDS.items():
                v = z[cand][sel][:, :, list(d)].ravel()
                v = v[np.isfinite(v)]
                cover, up, lo = np.mean(np.abs(v) <= 2), np.mean(v > 2), np.mean(v < -2)
                rows.append({"candidate": cand, "age_band": ab, "depth_band": db, "n_participants": int(sel.sum()),
                             "coverage_pm2": cover, "upper_tail": up, "lower_tail": lo,
                             "calibrated": bool(COVER[0] <= cover <= COVER[1] and TAIL[0] <= up <= TAIL[1]
                                                and TAIL[0] <= lo <= TAIL[1]),
                             "descriptive_only": ab == "28-49"})
    return pd.DataFrame(rows)


def mll(lp, c):
    older = c["older"]
    common = np.all([np.isfinite(lp[k][older]) for k in CANDIDATES], axis=0)
    per = {k: np.where(common, lp[k][older], 0).sum((1, 2)) / common.sum((1, 2)) for k in CANDIDATES}
    rng = np.random.default_rng(SEED)
    n = older.sum()
    idx = rng.integers(n, size=(DRAWS, n))
    rows = []
    for k in CANDIDATES:
        rows.append({"candidate": k, "mll": per[k].mean(), "n_participants": int(n),
                     "n_positions_mean": float(common.sum((1, 2)).mean())})
    diffs = []
    for k in ("Z1", "Z2"):
        dlt = per[k] - per["Z0"]
        boot = dlt[idx].mean(1)
        diffs.append({"comparison": f"{k} - Z0", "estimate": dlt.mean(), "ci_low": np.quantile(boot, .025),
                      "ci_high": np.quantile(boot, .975)})
    dlt = per["Z2"] - per["Z1"]
    boot = dlt[idx].mean(1)
    diffs.append({"comparison": "Z2 - Z1", "estimate": dlt.mean(), "ci_low": np.quantile(boot, .025),
                  "ci_high": np.quantile(boot, .975)})
    pd.DataFrame({"subject_id": c["ids"][older], **{f"mll_{k}": per[k] for k in CANDIDATES}})
    return pd.DataFrame(rows), pd.DataFrame(diffs), per


def decide(diffs, cal):
    n_ok = {k: int(cal[(cal.candidate == k) & ~cal.descriptive_only].calibrated.sum()) for k in CANDIDATES}
    d = diffs.set_index("comparison")
    ok = {k: bool(d.loc[f"{k} - Z0", "ci_low"] > 0 and n_ok[k] >= n_ok["Z0"]) for k in ("Z1", "Z2")}
    if ok["Z1"] and ok["Z2"]:
        choice = "Z2" if d.loc["Z2 - Z1", "estimate"] > 0 else "Z1"
    else:
        choice = next((k for k in ("Z1", "Z2") if ok[k]), "Z0")
    return {"calibrated_cells": n_ok, "meets_rule": ok, "selected": choice}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    out = ROOT / ("v4z_smoke" if smoke else "v4z")
    (out / "folds").mkdir(parents=True, exist_ok=True)
    c = cohort(smoke)
    fold = folds(c["age"])
    if args.fold is not None:
        r = run_fold(c, args.fold, out, fold)
        print({k: v for k, v in r.items() if np.isscalar(v)})
        return
    if not args.summarize:
        for k in range(N_FOLDS):
            run_fold(c, k, out, fold)
    z, lp, meta = gather(c, out)
    cal = calibration(z, c)
    table, diffs, per = mll(lp, c)
    decision = decide(diffs, cal)
    cal.to_csv(out / "calibration_by_ageband.csv", index=False)
    table.to_csv(out / "mll.csv", index=False)
    diffs.to_csv(out / "mll_differences.csv", index=False)
    pd.DataFrame({"subject_id": c["ids"][c["older"]], **{f"mll_{k}": per[k] for k in CANDIDATES}}).to_csv(
        out / "participant_mll.csv", index=False)
    pd.DataFrame({"subject_id": c["ids"], "age": c["age"], "older_cn": c["older"], "fold": fold}).to_csv(
        out / "folds.csv", index=False)
    print(cal.round(4).to_string()), print(table.to_string()), print(diffs.to_string()), print(decision)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "config_sha256": hashlib.sha256(json.dumps([BANDWIDTH, N_FOLDS, SEED, DRAWS, AGE_BANDS, COVER, TAIL]
                                                   ).encode()).hexdigest(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode,
        "n": int(len(c["ids"])), "n_older": int(c["older"].sum()),
        "spline_knots_decades": spline_knots(c["age"]).tolist(), "decision": decision, **meta,
        "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
