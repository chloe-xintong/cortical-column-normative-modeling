"""R7-B B8 exploratory: per-component burden (PC1, PC2, PC3, each |Z| > 2) beside the B6 controls.

Cohort G (CN 156, MCI 15, AD 6); cognition in G (user decision 2026-12-08).
Each burden standardized in older CN. MCI - CN and AD - CN adjusted differences (CN SD) and
cognition beta per CN SD: OLS with age, sex, coverage, HC3 95% CI. AUC: percentile 95% CI from
10,000 participant bootstrap replicates resampled within diagnosis (one resample per replicate,
shared by all measures; seed 20261207). Estimates and CI only, no p values (exploratory).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from analysis_results.normative_pcan.clinical_Z import run_controls as rc

OUT = Path(__file__).resolve().parent
MEASURES = [("pc1_two_sided", "PC1 burden (PCA-N)"), ("pc2_two_sided", "PC2 burden (PCA-N)"),
            ("pc3_two_sided", "PC3 burden (PCA-N)"), ("burden", "PC1–PC3 burden (PCA-N, primary)"),
            ("region_burden", "DK region mean MD"), ("thickness_burden", "Node thickness")]
GROUP = "C(diagnosis_at_scan, Treatment(reference='Normal'))"


def main():
    d = pd.read_csv(OUT / "controls/participant_table_with_controls.csv")
    d = d.loc[d.cohort_G].reset_index(drop=True)
    cn = d.diagnosis_at_scan.eq("Normal")
    keys = [m for m, _ in MEASURES]
    rows = []
    for m, label in MEASURES:
        dd = d.assign(bz=(d[m] - d.loc[cn, m].mean()) / d.loc[cn, m].std(ddof=1))
        g = smf.ols(f"bz ~ {GROUP} + {rc.COVS}", dd).fit(cov_type="HC3")
        c = smf.ols(f"global_cognition ~ bz + {rc.COVS}", dd).fit(cov_type="HC3")
        for name, model, term in (("MCI_minus_CN_sd", g, f"{GROUP}[T.MCI]"), ("AD_minus_CN_sd", g, f"{GROUP}[T.AD]"),
                                  ("cognition_beta_per_cn_sd", c, "bz")):
            lo, hi = model.conf_int().loc[term]
            rows.append(dict(measure=m, label=label, metric=name, estimate=model.params[term], ci_low=lo, ci_high=hi,
                             ci_method="HC3"))
    point = rc.metrics(d, keys)
    rng = np.random.default_rng(rc.SEED)
    groups = [np.flatnonzero(d.diagnosis_at_scan.eq(x)) for x in ("Normal", "MCI", "AD")]
    boot = np.empty((rc.DRAWS, len(keys), 2))
    for i in range(rc.DRAWS):
        r = rc.metrics(d.iloc[np.concatenate([rng.choice(x, len(x)) for x in groups])], keys)
        boot[i] = [r[m][3:5] for m in keys]
    for j, (m, label) in enumerate(MEASURES):
        for k, name in enumerate(("AUC_MCI_vs_CN", "AUC_AD_vs_CN")):
            lo, hi = np.quantile(boot[:, j, k], [.025, .975])
            rows.append(dict(measure=m, label=label, metric=name, estimate=point[m][3 + k], ci_low=lo, ci_high=hi,
                             ci_method="bootstrap percentile"))
    t = pd.DataFrame(rows).assign(n=len(d))
    t.to_csv(OUT / "pc_burden_comparison.csv", index=False)
    wide = t.assign(v=t.apply(lambda r: f"{r.estimate:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]", axis=1)).pivot(
        index="label", columns="metric", values="v").loc[[l for _, l in MEASURES]]
    wide = wide[["MCI_minus_CN_sd", "AD_minus_CN_sd", "AUC_MCI_vs_CN", "AUC_AD_vs_CN", "cognition_beta_per_cn_sd"]]
    wide.to_csv(OUT / "pc_burden_comparison_table.csv")
    print(wide.to_string())


if __name__ == "__main__":
    main()
