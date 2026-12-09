"""A8 Z2 mean trajectory and 55–75 delta point estimates, without bootstrap inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import pca_n, task4, v4z

OUT = Path(__file__).resolve().parent


def fixed_design(age, thickness, knots):
    n = len(age)
    fixed = np.column_stack([np.ones(n), v4z.natural_spline(age, knots), np.full(n, .5)])
    return np.concatenate([np.broadcast_to(fixed[:, None, :], (n, len(thickness), 4)),
                           np.broadcast_to(thickness[None, :, None], (n, len(thickness), 1))], axis=-1)


def main():
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c["y"], "log")
    young = ~c["older"]
    mu = pca_n.node_mean(ly[young])
    P, _ = pca_n.pca_basis(ly[young] - mu)
    if not P[:7, 1].mean() < P[14:, 1].mean():
        raise RuntimeError("Unexpected PC2 orientation")
    P[:, 1] *= -1
    scores = ly @ P
    knots = v4z.spline_knots(c["age"])
    train = np.arange(len(c["ids"]))
    model = v4z.fit_candidate(scores, v4z.design(c, train, "Z2", knots),
                               c["age"], c["weights"], hetero=True, scale="raw")
    with np.errstate(invalid="ignore"):
        thick = np.nanmean(c["thick"], axis=0)
        sd_young = np.nanstd(scores[young], axis=0, ddof=1)
    grid = np.unique(np.r_[np.linspace(c["age"].min(), c["age"].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(model["fit"], fixed_design(grid, thick, knots))
    pc_mean = np.nanmean(means, axis=1)
    rows = [{"age": a, **{f"PC{j+1}": pc_mean[i, j] for j in range(3)}} for i, a in enumerate(grid)]
    pd.DataFrame(rows).to_csv(OUT / "a8_whole_cortex_trajectory_point.csv", index=False)
    i55, i75 = np.searchsorted(grid, [55., 75.])
    delta = means[i75] - means[i55]
    teq = delta / sd_young
    pd.DataFrame({"node_position": np.arange(len(delta)),
                  **{f"PC{j+1}_delta": delta[:, j] for j in range(3)},
                  **{f"PC{j+1}_delta_T_equivalent": teq[:, j] for j in range(3)}}).to_csv(
                      OUT / "a8_node_delta_point.csv", index=False)
    depth = np.einsum("anc,dc->and", means, P)
    bands = {"outer": range(0,7), "middle": range(7,14), "inner": range(14,21)}
    pd.DataFrame({"age": grid, **{b: np.nanmean(depth[:,:,list(ix)], axis=(1,2))
                                  for b, ix in bands.items()}}).to_csv(
                                      OUT / "a8_depth_trajectory_point.csv", index=False)
    (OUT / "a8_point_metadata.json").write_text(json.dumps({
        "preregistration_commit": "6777b20", "n_cn": len(c["ids"]),
        "n_young": int(young.sum()), "n_older": int((~young).sum()),
        "age_knots_decades": knots.tolist(), "covariates": "CN mean thickness, sex average",
        "inference_complete": False}, indent=2))


if __name__ == "__main__":
    main()
