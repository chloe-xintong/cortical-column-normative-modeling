"""Post hoc, exploratory: does PC1 mean deviation add to node-thickness burden? (requested 2026-12-08)

Predictors: node thickness burden (B6 control, |Z| > 2 fraction) and PC1 mean deviation (mean of node PC1 Z
over the whole cortex, Z2, CN out of fold). Both standardised by the older-CN mean and SD (identical to
in-sample standardisation in the CN-only analysis).

1. Cognition, in older CN (n = 156) and cohort G (n = 177):
   a. thickness only:  GCC ~ thick_z + age + sex + coverage (OLS, HC3)
   b. both:            GCC ~ thick_z + pc1_z + age + sex + coverage; partial beta of each with 95% CI
   c. 10-fold CV R^2 of (b) minus (a): one fixed split (seed 20261208), out-of-fold predictions;
      CI from 10,000 participant bootstrap replicates of the out-of-fold squared errors (no refit,
      so no participant enters both training and test sets)
2. AD vs CN in cohort G (descriptive, AD n = 6): logistic regression, thickness only vs thickness + PC1
   (predictors only, no covariates); leave-one-out predicted probabilities; AUC and paired difference with
   percentile CI from 10,000 bootstrap replicates within diagnosis (no refit).
Estimates and CI only, no p values.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from analysis_results.normative_pcan.clinical_Z import run_controls as rc

OUT = Path(__file__).resolve().parent
SEED, DRAWS, K = 20261208, 10_000, 10
COVS = rc.COVS


def data():
    z = np.load(OUT / "z2_pcan.npy")[:, :, 0].astype(float)
    f = pd.read_csv(OUT / "controls/participant_table_with_controls.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f["pc1_mean_z"] = np.nanmean(z, axis=1)
    cn = f.cohort_G & f.diagnosis_at_scan.eq("Normal")
    for src, dst in (("thickness_burden", "thick_z"), ("pc1_mean_z", "pc1_z")):
        f[dst] = (f[src] - f.loc[cn, src].mean()) / f.loc[cn, src].std(ddof=1)
    return f


def design(d, cols):
    x = np.column_stack([np.ones(len(d)), d.age_at_scan, d.SUBJECT_SEX.eq(2), d.coverage_fraction]
                        + [d[c] for c in cols]).astype(float)
    return x


def cv_delta(d, rng):
    y = d.global_cognition.to_numpy(float)
    fold = rng.permutation(np.arange(len(d)) % K)
    pred = {}
    for name, cols in (("thick", ["thick_z"]), ("both", ["thick_z", "pc1_z"])):
        x, p = design(d, cols), np.empty(len(d))
        for k in range(K):
            tr, te = fold != k, fold == k
            p[te] = x[te] @ np.linalg.lstsq(x[tr], y[tr], rcond=None)[0]
        pred[name] = p
    def r2(idx):
        sst = ((y[idx] - y[idx].mean()) ** 2).sum()
        return {m: 1 - ((y[idx] - pred[m][idx]) ** 2).sum() / sst for m in pred}
    full = r2(np.arange(len(d)))
    boot = np.array([[(r := r2(i))["both"] - r["thick"]] for i in rng.integers(len(d), size=(DRAWS, len(d)))])[:, 0]
    return full, boot


def cognition(d, label, rng):
    rows = []
    a = smf.ols(f"global_cognition ~ thick_z + {COVS}", d).fit(cov_type="HC3")
    b = smf.ols(f"global_cognition ~ thick_z + pc1_z + {COVS}", d).fit(cov_type="HC3")
    for model, name, term in ((a, "thickness only", "thick_z"), (b, "thickness + PC1", "thick_z"),
                              (b, "thickness + PC1", "pc1_z")):
        lo, hi = model.conf_int().loc[term]
        rows.append(dict(sample=label, n=int(model.nobs), model=name, quantity=f"beta {term}",
                         estimate=model.params[term], ci_low=lo, ci_high=hi, ci_method="HC3"))
    full, boot = cv_delta(d, rng)
    for m, v in full.items():
        rows.append(dict(sample=label, n=len(d), model="thickness only" if m == "thick" else "thickness + PC1",
                         quantity="10-fold CV R2", estimate=v, ci_low=np.nan, ci_high=np.nan, ci_method=""))
    rows.append(dict(sample=label, n=len(d), model="(thickness + PC1) - thickness only", quantity="delta 10-fold CV R2",
                     estimate=full["both"] - full["thick"], ci_low=np.quantile(boot, .025),
                     ci_high=np.quantile(boot, .975), ci_method=f"bootstrap of OOF errors, {DRAWS}"))
    return rows


def ad_loo(d, rng):
    d = d.loc[d.diagnosis_at_scan.isin(["Normal", "AD"])].reset_index(drop=True)
    y = d.diagnosis_at_scan.eq("AD").to_numpy(int)
    prob = {}
    for name, cols in (("thickness only", ["thick_z"]), ("thickness + PC1", ["thick_z", "pc1_z"])):
        x = sm.add_constant(d[cols].to_numpy(float))
        p = np.empty(len(d))
        for i in range(len(d)):
            m = np.arange(len(d)) != i
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p[i] = sm.Logit(y[m], x[m]).fit(disp=0).predict(x[i:i + 1])[0]
        prob[name] = p
    auc = lambda p, idx: rc.auc(p[idx][y[idx] == 1], p[idx][y[idx] == 0])
    allidx = np.arange(len(d))
    g = [np.flatnonzero(y == 0), np.flatnonzero(y == 1)]
    boot = []
    for _ in range(DRAWS):
        idx = np.concatenate([rng.choice(x, len(x)) for x in g])
        boot.append([auc(prob[m], idx) for m in prob])
    boot = np.array(boot)
    rows = []
    for j, m in enumerate(prob):
        lo, hi = np.quantile(boot[:, j], [.025, .975])
        rows.append(dict(sample="G: AD vs CN", n=len(d), model=m, quantity="LOO AUC", estimate=auc(prob[m], allidx),
                         ci_low=lo, ci_high=hi, ci_method=f"bootstrap within group, {DRAWS}"))
    dl = boot[:, 1] - boot[:, 0]
    rows.append(dict(sample="G: AD vs CN", n=len(d), model="(thickness + PC1) - thickness only",
                     quantity="delta LOO AUC", estimate=rows[1]["estimate"] - rows[0]["estimate"],
                     ci_low=np.quantile(dl, .025), ci_high=np.quantile(dl, .975),
                     ci_method=f"paired bootstrap within group, {DRAWS}"))
    return rows


def main():
    f = data()
    g = f.loc[f.cohort_G & f.global_cognition.notna()].reset_index(drop=True)
    cn = g.loc[g.diagnosis_at_scan.eq("Normal")].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    rows = cognition(cn, "older CN", rng) + cognition(g, "G", rng) + ad_loo(g, rng)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "cognition_increment.csv", index=False)
    (OUT / "cognition_increment_metadata.json").write_text(json.dumps({
        "status": "post hoc exploratory, requested 2026-12-08", "seed": SEED, "draws": DRAWS, "folds": K,
        "pc1_mean_deviation": "mean of node PC1 Z over whole cortex (Z2, CN OOF)",
        "standardisation": "older-CN mean and SD", "ad_note": "AD n = 6; descriptive only"}, indent=2))
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
