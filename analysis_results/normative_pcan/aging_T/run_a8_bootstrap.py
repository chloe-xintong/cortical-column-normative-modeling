"""One preregistered, stratified A8 bootstrap replicate per Slurm array task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from analysis_results.figure6_modeling import pca_n, task4, task6, v4z
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "a8_bootstrap"
SEED = 20261206
N_DRAWS = 2000


def align_basis(basis: np.ndarray, reference: np.ndarray) -> np.ndarray:
    similarity = np.abs(reference.T @ basis)
    row, col = linear_sum_assignment(-similarity)
    if not np.array_equal(np.sort(row), np.arange(3)):
        raise RuntimeError("PCA component assignment failed")
    aligned = np.empty_like(reference)
    for j, k in zip(row, col):
        sign = np.sign(reference[:, j] @ basis[:, k])
        if sign == 0:
            raise RuntimeError("Unidentified PCA component sign")
        aligned[:, j] = basis[:, k] * sign
    return aligned


def replicate(draw: int) -> Path:
    if not 0 <= draw < N_DRAWS:
        raise ValueError(f"draw must be 0..{N_DRAWS - 1}")
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / f"draw_{draw:04d}.npz"
    if output.exists():
        with np.load(output) as saved:
            if int(saved["draw"]) == draw and saved["delta_teq"].shape == (4687, 3):
                return output
        raise RuntimeError(f"Existing draw is invalid: {output}")

    c = v4z.cohort(False)
    ly = task4.transform_profiles(c["y"], "log")
    young = np.flatnonzero(~c["older"])
    older = np.flatnonzero(c["older"])
    if (len(young), len(older), ly.shape[1:]) != (37, 156, (4687, 21)):
        raise RuntimeError("A8 cohort or profile shape changed")

    # Frozen aligned orientation: positive PC2 means outer MD > inner MD.
    frozen = pd.read_csv(ROOT.parent.parent / "figure6_modeling/outputs/pca_n/basis_loadings.csv")[["PC1", "PC2", "PC3"]].to_numpy()
    frozen[:, 1] *= -1
    if not (frozen[:7, 1].mean() > 0 > frozen[14:, 1].mean()):
        raise RuntimeError("Frozen PC2 orientation changed")

    rng = np.random.default_rng(np.random.SeedSequence([SEED, draw]))
    y_sample = rng.choice(young, len(young), replace=True)
    o_sample = rng.choice(older, len(older), replace=True)
    sample = np.r_[y_sample, o_sample]

    mean_young = pca_n.node_mean(ly[y_sample])
    basis, _ = pca_n.pca_basis(ly[y_sample] - mean_young)
    basis = align_basis(basis, frozen)
    scores = ly @ basis
    with np.errstate(invalid="ignore"):
        sd_young = np.nanstd(scores[y_sample], axis=0, ddof=1)
        thickness = np.nanmean(c["thick"][sample], axis=0)
    bad_sd = ~np.isfinite(sd_young) | (sd_young <= 0)
    n_sd_fallback = int(bad_sd.sum())
    if n_sd_fallback:
        with np.errstate(invalid="ignore"):
            sd_original = np.nanstd(scores[young], axis=0, ddof=1)
        if not np.isfinite(sd_original[bad_sd]).all() or (sd_original[bad_sd] <= 0).any():
            raise RuntimeError("Original young SD fallback is not finite and positive")
        sd_young[bad_sd] = sd_original[bad_sd]
    knots = v4z.spline_knots(c["age"])  # Fixed at the original full-CN values.
    fit = v4z.fit_candidate(scores[sample], v4z.design(c, sample, "Z2", knots),
                            c["age"][sample], c["weights"], hetero=True, scale="raw")
    ages = np.unique(np.r_[np.linspace(c["age"].min(), c["age"].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(fit["fit"], fixed_design(ages, thickness, knots))
    i55, i75 = np.searchsorted(ages, [55., 75.])
    delta = means[i75] - means[i55]
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_teq = delta / sd_young
    bad_delta = ~np.isfinite(delta_teq)
    n_delta_fallback = int(bad_delta.sum())
    if n_delta_fallback:
        point = pd.read_csv(ROOT / "a8_node_delta_point.csv")
        point_teq = point[[f"PC{j}_delta_T_equivalent" for j in range(1, 4)]].to_numpy()
        if point_teq.shape != delta_teq.shape or not np.isfinite(point_teq[bad_delta]).all():
            raise RuntimeError("Full-CN A8 point fallback is invalid")
        delta_teq[bad_delta] = point_teq[bad_delta]
    if not np.isfinite(delta_teq).all():
        raise RuntimeError("Nonfinite A8 T-equivalent delta")

    depth = np.einsum("anc,dc->and", means, basis)
    bands = np.stack([np.nanmean(depth[:, :, sl], axis=(1, 2))
                      for sl in (slice(0, 7), slice(7, 14), slice(14, 21))], axis=1)
    trajectory = np.nanmean(means, axis=1)
    meta = task6.load(False)["metadata"]
    labels = meta["hemisphere"].astype(str) + "_" + meta["dk_label_name"].astype(str)
    unique = sorted(labels.unique())
    if len(unique) != 68:
        raise RuntimeError(f"Expected 68 DK regions, got {len(unique)}")
    regions = np.stack([np.nanmean(delta_teq[labels.eq(label).to_numpy()], axis=0)
                        for label in unique])
    temp = OUT / f"draw_{draw:04d}.tmp.npz"
    np.savez_compressed(temp, draw=draw, n_sd_fallback=n_sd_fallback,
                        n_delta_fallback=n_delta_fallback,
                        delta_teq=delta_teq.astype("f4"),
                        region_teq=regions.astype("f4"), region_names=np.array(unique),
                        ages=ages.astype("f4"), trajectory=trajectory.astype("f4"),
                        depth_bands=bands.astype("f4"))
    temp.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draw", type=int, required=True)
    args = parser.parse_args()
    path = replicate(args.draw)
    print(json.dumps({"draw": args.draw, "output": str(path), "seed": SEED}))


if __name__ == "__main__":
    main()
