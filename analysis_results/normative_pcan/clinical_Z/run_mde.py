"""S6-4: minimum detectable effect (MDE) for the primary tests at the achieved sample sizes (post hoc).

Power 0.80, two-sided; alpha 0.05 and 0.05/3 (most stringent Holm step for the three-test family).
Group tests (P1a MCI n = 15, P1b AD n = 6, vs CN n = 156): two-sample t (noncentral t, statsmodels
TTestIndPower), MDE as standardised difference d in CN-SD units; also in percentage points of the
primary burden (d x CN SD) and as the AUC implied under normality, Phi(d / sqrt 2).
Cognition (cohort G n = 177; older CN n = 156): partial correlation with 3 covariates (age, sex,
coverage), noncentral t with df = n - 5; MDE as partial r and approximate beta per SD burden
(r x SD of GCC in the sample, ignoring covariate-explained variance). Observed estimates beside.
Covariate adjustment is ignored for the group tests (it can only shrink the MDE slightly).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.power import TTestIndPower

OUT = Path(__file__).resolve().parent
POWER = .80
ALPHAS = (.05, .05 / 3)


def mde_r(n, k, alpha):
    df = n - k - 2
    tc = stats.t.ppf(1 - alpha / 2, df)
    def power(r):
        nc = r / np.sqrt(1 - r ** 2) * np.sqrt(df)
        return stats.nct.sf(tc, df, nc) + np.nan_to_num(stats.nct.cdf(-tc, df, nc)) - POWER
    return optimize.brentq(power, 1e-6, .6)


def main():
    f = pd.read_csv(OUT / "controls/participant_table_with_controls.csv")
    g = f.loc[f.cohort_G]
    cn = g.loc[g.diagnosis_at_scan.eq("Normal")]
    sd_cn = cn.burden.std(ddof=1)
    obs = pd.read_csv(OUT / "primary_results_cognitionG.csv")
    ctrl = pd.read_csv(OUT / "controls/control_comparison.csv")
    o = ctrl[ctrl.measure.eq("burden")].set_index("metric")
    rows = []
    for test, grp, n1 in (("P1a MCI − CN", "MCI", 15), ("P1b AD − CN", "AD", 6)):
        n1 = int(g.diagnosis_at_scan.eq(grp).sum())
        for a in ALPHAS:
            d = TTestIndPower().solve_power(nobs1=len(cn), ratio=n1 / len(cn), alpha=a, power=POWER)
            obs_d = o.loc["P1a_MCI_minus_CN_sd" if grp == "MCI" else "P1b_AD_minus_CN_sd"]
            obs_auc = o.loc["AUC_MCI_vs_CN" if grp == "MCI" else "AUC_AD_vs_CN"]
            rows.append(dict(test=test, n=f"{n1} vs {len(cn)}", alpha=round(a, 4), mde=d, mde_unit="CN SD (d)",
                             mde_pp=100 * d * sd_cn, mde_auc=stats.norm.cdf(d / np.sqrt(2)),
                             observed=obs_d.estimate, observed_ci=f"[{obs_d.ci_low:.2f}, {obs_d.ci_high:.2f}]",
                             observed_auc=obs_auc.estimate))
    p2 = obs[obs.test.eq("P2")].set_index("analysis")
    for label, sample, key in (("P2 cognition, G", g, "primary (cognition in G)"),
                               ("P2 cognition, older CN", cn, "sensitivity: P2 in older CN only")):
        s = sample.loc[sample.global_cognition.notna()]
        sd_y = s.global_cognition.std(ddof=1)
        r_obs = p2.loc[key]
        for a in ALPHAS:
            r = mde_r(len(s), 3, a)
            rows.append(dict(test=label, n=str(len(s)), alpha=round(a, 4), mde=r, mde_unit="partial r",
                             mde_beta_per_sd=r * sd_y, gcc_sd=sd_y, observed=r_obs.estimate,
                             observed_ci=f"[{r_obs.ci_low:.2f}, {r_obs.ci_high:.2f}]",
                             observed_unit="beta per SD burden (SD within sample)"))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "mde.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
