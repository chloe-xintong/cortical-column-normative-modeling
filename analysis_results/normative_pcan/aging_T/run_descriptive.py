"""NM-PCA A1/A2 point estimates; inference is reserved for preregistered bootstrap."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis_results.figure6_modeling import pca_n, task4, v4z


OUT = Path(__file__).resolve().parent


def main():
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c["y"], "log")
    young = np.flatnonzero(~c["older"])
    older = np.flatnonzero(c["older"])
    mu = pca_n.node_mean(ly[young])
    basis, _ = pca_n.pca_basis(ly[young] - mu)
    # Verify the sign before scoring or inspecting any new A result.
    outer = basis[:7, 1].mean()
    inner = basis[14:, 1].mean()
    if not outer < inner:
        raise ValueError("Frozen PC2 orientation changed; review preregistration")
    basis[:, 1] *= -1
    score = ly @ basis
    fit = task4.pool_with_weights(
        task4.fit_profiles(score[young], pca_n.young_design(c, young), "raw", centered=True),
        c["weights"], False, "none")
    t_old, _, _ = pca_n.score(fit, score[older], pca_n.young_design(c, older))
    # LOO scores are recomputed with a leave-one-out basis, then aligned to the
    # frozen orientation. Component matching is retained for the bootstrap code.
    t_young = np.full((len(young), score.shape[1], 3), np.nan)
    for i, row in enumerate(young):
        tr = np.delete(young, i)
        mu_i = pca_n.node_mean(ly[tr])
        b_i, _ = pca_n.pca_basis(ly[tr] - mu_i)
        corr = np.abs(basis.T @ b_i)
        from scipy.optimize import linear_sum_assignment
        a, b = linear_sum_assignment(-corr)
        aligned = np.empty_like(b_i)
        for j, k in zip(a, b):
            aligned[:, j] = b_i[:, k] * np.sign(basis[:, j] @ b_i[:, k])
        s_i = ly @ aligned
        fit_i = task4.pool_with_weights(
            task4.fit_profiles(s_i[tr], pca_n.young_design(c, tr), "raw", centered=True),
            c["weights"], False, "none")
        t_i, _, _ = pca_n.score(fit_i, s_i[row:row+1], pca_n.young_design(c, np.array([row])))
        t_young[i] = t_i[0]
    t = np.concatenate([t_young, t_old])
    with np.errstate(invalid="ignore"):
        participant = np.nanmean(t, axis=1)
    bands = np.array([v4z.age_band(a) for a in c["age"]])
    rows = []
    for band in v4z.AGE_BANDS:
        selected = bands == band
        for pc in range(3):
            vals = participant[selected, pc]
            rows.append(dict(age_band=band, pc=pc+1, n_participants=len(vals),
                             mean_T=np.nanmean(vals), sd_T=np.nanstd(vals, ddof=1)))
    pd.DataFrame(rows).to_csv(OUT / "a1_ageband_point_estimates.csv", index=False)
    slopes = []
    for pc in range(3):
        fit_s = sm.OLS(participant[older, pc], sm.add_constant(c["age"][older] / 10)).fit()
        slopes.append(dict(pc=pc+1, n_participants=len(older), slope_per_decade=fit_s.params[1]))
    pd.DataFrame(slopes).to_csv(OUT / "a2_older_slope_point_estimates.csv", index=False)
    (OUT / "run_metadata.json").write_text(json.dumps(dict(
        preregistration_commit="6777b20", run_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(), n_young=len(young),
        n_older=len(older), pc2_flip=True, inference_complete=False), indent=2))


if __name__ == "__main__":
    main()
