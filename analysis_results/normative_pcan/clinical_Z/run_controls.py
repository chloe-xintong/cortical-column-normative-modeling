"""R7-B B6 control models (Fig 7c) and the cohort-G comparison table.

Two controls in the same Z2 framework as PCA-N/Z2 (193 all-age CN reference,
natural age spline df 2, sex, log variance linear in age, CN 5-fold OOF, non-CN
scored by the full-reference fit, predictive t z, burden = fraction |z| > 2):
  region  DK 68 region mean (over nodes and depths) of log MD; covariate region
          mean thickness; no spatial pooling (identity kernel)
  thick   ico4 node FreeSurfer thickness, raw scale; no thickness covariate;
          5 mm pooling
Comparison (user decision 2026-12-08: cognition in cohort G is the main analysis):
each burden standardized in older CN; P1a/P1b adjusted differences (CN SD units),
P2 beta per CN-SD burden (cohort G), MCI/AD vs CN AUC. Column minus control
differences: paired participant bootstrap, 10,000 draws, seed 20261207,
resampling within diagnosis groups.
"""
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.sparse import eye
from scipy.stats import rankdata

from analysis_results.figure6_modeling import fig7_r7, task4, task6, v4z
from analysis_results.figure6_new import run_young_reference as base

OUT = Path(__file__).resolve().parent
CTRL = OUT / "controls"
SEED, DRAWS = 20261207, 10_000
COVS = "age_at_scan + C(SUBJECT_SEX) + coverage_fraction"


def fixed_design(age, sex, knots, extra=None):
    cols = [np.ones(len(age)), *v4z.natural_spline(age, knots).T, (sex == 2).astype(float)]
    return np.column_stack(cols)


def broadcast(fixed, units, extra=None):
    x = np.broadcast_to(fixed[:, None], (len(fixed), units, fixed.shape[1]))
    if extra is not None:
        x = np.concatenate([x, extra[..., None]], axis=-1)
    return np.ascontiguousarray(x, dtype=float)


def score(y, extra, ref, rows_nonref, y_nonref, extra_nonref, weights):
    """OOF z for older CN, full-reference z for non-reference rows; y on raw scale of the model."""
    knots = v4z.spline_knots(ref["age"])
    folds = v4z.folds(ref["age"])
    units = y.shape[1]
    xr = broadcast(fixed_design(ref["age"], ref["sex"], knots), units, extra)
    z_ref = np.full(y.shape, np.nan, np.float32)
    for k in range(5):
        train = np.flatnonzero(folds != k)
        test = np.flatnonzero((folds == k) & ref["older"])
        m = v4z.fit_candidate(y[train], xr[train], ref["age"][train], weights, hetero=True, scale="raw")
        z_ref[test] = v4z.predict(m, y[test], xr[test], ref["age"][test], scale="raw")[0]
    m = v4z.fit_candidate(y, xr, ref["age"], weights, hetero=True, scale="raw")
    age, sex = rows_nonref.actual_age.to_numpy(float), rows_nonref.SUBJECT_SEX.to_numpy(float)
    xn = broadcast(fixed_design(age, sex, knots), units, extra_nonref)
    z_non = v4z.predict(m, y_nonref, xn, age, scale="raw")[0]
    return z_ref, z_non


def burden(z):
    zz = z.reshape(len(z), -1)
    v = np.isfinite(zz)
    return (v & (np.abs(zz) > 2)).sum(1) / v.sum(1)


def region_means(logmd, thick, labels, regions):
    out_md = np.full((len(logmd), len(regions), 1), np.nan)
    out_th = np.full((len(logmd), len(regions)), np.nan)
    with np.errstate(invalid="ignore"):
        for j, r in enumerate(regions):
            sel = labels == r
            out_md[:, j, 0] = np.nanmean(logmd[:, sel].reshape(len(logmd), -1), axis=1)
            out_th[:, j] = np.nanmean(thick[:, sel], axis=1)
    return out_md, out_th


def build_scores():
    ref = v4z.cohort(False)
    target = task6.load(False, r7=True)
    roster = pd.read_csv(OUT / "participant_table.csv")
    nonref_ids = roster.loc[~roster.diagnosis_at_scan.eq("Normal"), "subject_id"]
    tgt = target["targets"].set_index("subject_id")
    rows = tgt.loc[nonref_ids]
    mrow = target["targets"].subject_id.reset_index(drop=True).pipe(
        lambda s: pd.Index(s)).get_indexer(nonref_ids)
    md_meta = target["metadata"]
    names = md_meta.dk_label_name.astype(str)
    labels = (md_meta.hemisphere.astype(str) + "_" + names).to_numpy()
    labels[names.isin(["unknown", "corpuscallosum", "nan", "None", ""]).to_numpy()] = ""
    regions = sorted(set(labels) - {""})
    if len(regions) != 68:
        raise RuntimeError(f"Expected 68 DK regions, found {len(regions)}")
    ly_ref = task4.transform_profiles(ref["y"], "log")
    ly_non = task4.transform_profiles(target["y"][mrow], "log")
    th_non = target["x_z"][mrow, :, 3]
    md_r, th_r = region_means(ly_ref, ref["thick"], labels, regions)
    md_n, th_n = region_means(ly_non, th_non, labels, regions)
    ident = eye(len(regions), format="csr")
    zr_ref, zr_non = score(md_r, th_r, ref, rows, md_n, th_n, ident)
    zt_ref, zt_non = score(ref["thick"][..., None], None, ref, rows, th_non[..., None], None, ref["weights"])
    ids = list(ref["ids"][ref["older"]]) + list(nonref_ids)
    older = np.flatnonzero(ref["older"])
    out = pd.DataFrame({"subject_id": ids,
                        "region_burden": np.r_[burden(zr_ref[older]), burden(zr_non)],
                        "thickness_burden": np.r_[burden(zt_ref[older]), burden(zt_non)]})
    meta = {"n_regions": len(regions), "regions": regions, "n_nodes": int(ref["y"].shape[1]),
            "n_reference": int(len(ref["ids"])), "n_nonref": int(len(nonref_ids))}
    return out, meta


# ------------------------------------------------------------------ comparison
def ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def auc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(d, measures):
    """Fast point metrics for one (re)sample of cohort G."""
    cn = d.diagnosis_at_scan.eq("Normal").to_numpy()
    mci = d.diagnosis_at_scan.eq("MCI").to_numpy()
    ad = d.diagnosis_at_scan.eq("AD").to_numpy()
    cov = np.column_stack([np.ones(len(d)), d.age_at_scan, d.SUBJECT_SEX.eq(2), d.coverage_fraction]).astype(float)
    out = {}
    for m in measures:
        b = d[m].to_numpy(float)
        bz = (b - b[cn].mean()) / b[cn].std(ddof=1)
        g = ols(bz, np.column_stack([cov, mci, ad]))
        c = ols(d.global_cognition.to_numpy(float), np.column_stack([cov, bz]))
        out[m] = [g[-2], g[-1], c[-1], auc(b[mci], b[cn]), auc(b[ad], b[cn])]
    return out


METRICS = ["P1a_MCI_minus_CN_sd", "P1b_AD_minus_CN_sd", "P2_beta_per_cn_sd", "AUC_MCI_vs_CN", "AUC_AD_vs_CN"]


def compare(frame):
    d = frame.loc[frame.cohort_G].reset_index(drop=True)
    measures = ["burden", "region_burden", "thickness_burden"]
    cn = d.diagnosis_at_scan.eq("Normal")
    rows = []
    for m in measures:
        dd = d.assign(bz=(d[m] - d.loc[cn, m].mean()) / d.loc[cn, m].std(ddof=1))
        g = smf.ols(f"bz ~ C(diagnosis_at_scan, Treatment(reference='Normal')) + {COVS}", dd).fit(cov_type="HC3")
        c = smf.ols(f"global_cognition ~ bz + {COVS}", dd).fit(cov_type="HC3")
        for name, model, term in (("P1a_MCI_minus_CN_sd", g, "C(diagnosis_at_scan, Treatment(reference='Normal'))[T.MCI]"),
                                  ("P1b_AD_minus_CN_sd", g, "C(diagnosis_at_scan, Treatment(reference='Normal'))[T.AD]"),
                                  ("P2_beta_per_cn_sd", c, "bz")):
            ci = model.conf_int().loc[term]
            rows.append(dict(measure=m, metric=name, estimate=model.params[term], ci_low=ci.iloc[0], ci_high=ci.iloc[1],
                             ci_method="HC3", n=int(model.nobs)))
    point = metrics(d, measures)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(d.diagnosis_at_scan.eq(g)) for g in ("Normal", "MCI", "AD")]
    boot = np.empty((DRAWS, len(measures), len(METRICS)))
    for i in range(DRAWS):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        r = metrics(d.iloc[idx], measures)
        boot[i] = [r[m] for m in measures]
    for j, m in enumerate(measures):
        for k in (3, 4):
            lo, hi = np.quantile(boot[:, j, k], [.025, .975])
            rows.append(dict(measure=m, metric=METRICS[k], estimate=point[m][k], ci_low=lo, ci_high=hi,
                             ci_method="bootstrap percentile", n=len(d)))
    diffs = []
    for j, m in enumerate(measures[1:], start=1):
        for k, name in enumerate(METRICS):
            delta = boot[:, 0, k] - boot[:, j, k]
            lo, hi = np.quantile(delta, [.025, .975])
            diffs.append(dict(comparison=f"column x depth - {m}", metric=name,
                              estimate=point["burden"][k] - point[m][k], ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def main():
    t0 = time.time()
    CTRL.mkdir(exist_ok=True)
    cache = CTRL / "control_burden.csv"
    if cache.exists():
        ctrl = pd.read_csv(cache)
        meta = json.loads((CTRL / "run_metadata.json").read_text())["scores"]
    else:
        ctrl, meta = build_scores()
        ctrl.to_csv(cache, index=False)
        (CTRL / "run_metadata.json").write_text(json.dumps({"scores": meta}, indent=2))
    frame = pd.read_csv(OUT / "participant_table.csv").merge(ctrl, on="subject_id", how="left")
    if frame.loc[frame.cohort_G, ["region_burden", "thickness_burden"]].isna().any().any():
        raise RuntimeError("Missing control burden in cohort G")
    frame.to_csv(CTRL / "participant_table_with_controls.csv", index=False)
    est, diffs = compare(frame)
    est.to_csv(CTRL / "control_comparison.csv", index=False)
    diffs.to_csv(CTRL / "control_paired_differences.csv", index=False)
    (CTRL / "run_metadata.json").write_text(json.dumps({
        "scores": meta, "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO,
                                                            text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)), "seed": SEED, "draws": DRAWS,
        "bootstrap": "paired, resampling participants within CN/MCI/AD",
        "cognition_cohort": "G (user decision 2026-12-08; deviation from preregistered C)",
        "elapsed_seconds": time.time() - t0}, indent=2))
    print(est.round(3).to_string()); print(diffs.round(3).to_string())


if __name__ == "__main__":
    main()
