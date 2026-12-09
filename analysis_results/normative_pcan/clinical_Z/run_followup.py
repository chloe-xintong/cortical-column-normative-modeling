"""R7-B secondary measures and preplanned sensitivity checks from saved Z2 scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from analysis_results.figure6_modeling import fig7_r7

OUT = Path(__file__).resolve().parent


def save_tests(frame, measure, label):
    rows = fig7_r7.flatten(fig7_r7.all_tests(frame, measure), label)
    return pd.DataFrame(rows)


def main():
    z = np.load(OUT / "z2_pcan.npy")
    f = pd.read_csv(OUT / "participant_table.csv")
    cn = f.diagnosis_at_scan.eq("Normal").to_numpy()
    q = chi2.sf(np.nansum(z * z, axis=2), 3)
    full = np.isfinite(z).all(axis=2)
    zcol = norm.isf(q)
    f["column_burden"] = np.sum(full & (zcol > 2), axis=1) / np.sum(full, axis=1)
    sec = save_tests(f, "column_burden", "secondary column burden")
    sec = sec.drop(columns=["p_value"])
    sec.to_csv(OUT / "secondary_column.csv", index=False)
    thresholds = []
    hit = np.zeros(z.shape, dtype=bool)
    for j in range(3):
        lo, hi = np.nanquantile(z[cn, :, j], [norm.cdf(-2), norm.cdf(2)])
        hit[:, :, j] = (z[:, :, j] < lo) | (z[:, :, j] > hi)
        thresholds.append(dict(pc=j+1, lower=lo, upper=hi))
    pd.DataFrame(thresholds).to_csv(OUT / "empirical_thresholds.csv", index=False)
    valid = np.isfinite(z)
    f["empirical_burden"] = np.sum(valid & hit, axis=(1,2)) / np.sum(valid, axis=(1,2))
    f["coverage_ge_0_98"] = f.coverage_fraction >= .98
    sens = [save_tests(f, "empirical_burden", "S1 empirical thresholds")]
    sens.append(pd.DataFrame(fig7_r7.flatten(fig7_r7.cognition_test(f, "burden", adjust_dx=True),
                                              "S2 cognition + diagnosis")))
    sens.append(pd.DataFrame(fig7_r7.flatten(fig7_r7.cognition_test(f, "burden", cohort="cohort_G"),
                                              "S3 cognition in G")))
    sens.append(save_tests(f.loc[f.coverage_ge_0_98], "burden", "S4 coverage >=98%"))
    old = pd.read_csv(Path("analysis_results/figure6_modeling/outputs/fig7_r7/primary_results.csv"))
    old["analysis"] = "S5 original M01u Z R7 continuity"
    sens.append(old)
    pd.concat(sens, ignore_index=True).drop(columns=["p_value", "p_holm"], errors="ignore").to_csv(
        OUT / "sensitivity_results_partial.csv", index=False)
    # Exploratory PC-wise positive/negative and two-sided burdens. No p-values.
    exp = []
    for j in range(3):
        ok = np.isfinite(z[:,:,j])
        for direction, condition in (("two_sided", np.abs(z[:,:,j]) > 2),
                                     ("negative", z[:,:,j] < -2)):
            col = f"pc{j+1}_{direction}"
            f[col] = np.sum(ok & condition, axis=1) / np.sum(ok, axis=1)
            exp.append(save_tests(f, col, col).drop(columns=["p_value"]))
    pd.concat(exp, ignore_index=True).to_csv(OUT / "exploratory_pc_burden.csv", index=False)
    fig7_r7.select_examples(f).to_csv(OUT / "fig7a_examples.csv", index=False)
    f.to_csv(OUT / "participant_table.csv", index=False)
    (OUT / "followup_metadata.json").write_text(json.dumps({"status": "partial",
        "pending": ["control models", "paired bootstrap comparisons", "projection residual",
                    "cognition domains", "protocol sensitivity", "eddy QC"]}, indent=2))


if __name__ == "__main__":
    main()
