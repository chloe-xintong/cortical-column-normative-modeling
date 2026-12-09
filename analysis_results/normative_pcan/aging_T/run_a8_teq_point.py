"""A8 trajectories re-expressed relative to the young CN group (point estimates only).

Refits exactly the A8 Z2 mean model of run_a8_point.py (same cohort, basis, PC2 flip,
knots, design) and writes two additional tables; existing A8 outputs are not touched.

- a8_whole_cortex_trajectory_Teq_point.csv: per node, (mu(age) - young mean score) /
  young SD (ddof=1), i.e. the A8 T-equivalent definition, then averaged over nodes.
- a8_depth_trajectory_delta_young_point.csv: reconstructed depth-band log MD minus the
  young-group mean of the same 3-PC reconstruction (Delta log MD vs young).

The script also checks that its refit reproduces the saved A8 trajectory.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import pca_n, task4, v4z
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design

OUT = Path(__file__).resolve().parent
BANDS = {"outer": range(0, 7), "middle": range(7, 14), "inner": range(14, 21)}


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
        sd_young = np.nanstd(scores[young], axis=0, ddof=1)          # nodes x 3
        mean_young = np.nanmean(scores[young], axis=0)               # nodes x 3
    grid = np.unique(np.r_[np.linspace(c["age"].min(), c["age"].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(model["fit"], fixed_design(grid, thick, knots))

    saved = pd.read_csv(OUT / "a8_whole_cortex_trajectory_point.csv")
    check = np.nanmean(means, axis=1)
    if not (np.allclose(saved.age, grid) and np.allclose(saved[["PC1", "PC2", "PC3"]], check, rtol=1e-6, atol=1e-8)):
        raise RuntimeError("Refit does not reproduce a8_whole_cortex_trajectory_point.csv")

    with np.errstate(invalid="ignore"):
        teq = np.nanmean((means - mean_young[None]) / sd_young[None], axis=1)     # ages x 3
    pd.DataFrame({"age": grid, **{f"PC{j+1}": teq[:, j] for j in range(3)}}).to_csv(
        OUT / "a8_whole_cortex_trajectory_Teq_point.csv", index=False)

    depth = np.einsum("anc,dc->and", means, P)                       # ages x nodes x 21
    young_depth = np.einsum("pnc,dc->pnd", scores[young], P)        # young x nodes x 21
    rows = {"age": grid}
    for b, ix in BANDS.items():
        ref = np.nanmean(young_depth[:, :, list(ix)])
        rows[b] = np.nanmean(depth[:, :, list(ix)], axis=(1, 2)) - ref
    pd.DataFrame(rows).to_csv(OUT / "a8_depth_trajectory_delta_young_point.csv", index=False)

    (OUT / "a8_teq_point_metadata.json").write_text(json.dumps({
        "source_model": "run_a8_point.py (refit, reproduces saved trajectory)",
        "teq_definition": "node-wise (mu(age) - young mean score) / young SD (ddof=1), averaged over nodes",
        "depth_definition": "3-PC reconstructed band log MD minus young-group mean of the same reconstruction",
        "n_young": int(young.sum()), "n_cn": len(c["ids"]), "inference_complete": False}, indent=2))


if __name__ == "__main__":
    main()
