"""Slope-smoothing bias check for M01u (report only, no decision rule).

For each node and depth band, take each young participant's band-mean LOO z
and compute, across participants:
  r_thick   Pearson correlation of z with thickness (equivalently thickness - x̄ᵢ),
  sex_diff  mean z (sex code 2) - mean z (other).
M00 gives values near 0 by construction (OLS residuals are orthogonal to the
design). Pooled slopes leave a component of the local slope error in z, so a
pure-noise reference is needed: each node is recomputed with participant labels
permuted (one fixed permutation per node, seed 196), and the analytical
reference SD(r) ≈ 1/sqrt(n - 1) is also reported.
"""
import argparse
import subprocess
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel.freesurfer as fs
import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.smoothing_bias import BANDS, SURF, mask_rings, ring_group
from analysis_results.figure6_modeling.task4_nested import inputs
from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
SOURCE = "task4_log_a1"
MODELS = {"M00": 0, "M01u": 4}   # shard positions in the a1 run


def band_z(shards, nodes, models):
    """participants x model x node x band array of band-mean LOO z."""
    out = np.full((len(shards), len(models), len(nodes), len(BANDS)), np.nan)
    for i, path in enumerate(shards):
        with np.load(path, allow_pickle=False) as data:
            z = data["z"][list(models.values())][:, nodes]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for b, depths in enumerate(BANDS.values()):
                out[i, :, :, b] = np.nanmean(z[..., list(depths)], axis=-1)
    return out


def column_statistics(z, thickness, sex):
    """Across-participant correlation with thickness and sex mean difference.

    z: participants x columns; thickness: participants x columns; sex: participants x columns (0/1).
    """
    ok = np.isfinite(z) & np.isfinite(thickness) & np.isfinite(sex)
    n = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        zc = np.where(ok, z, 0)
        tc = np.where(ok, thickness, 0)
        zc = np.where(ok, zc - zc.sum(0) / n, 0)
        tc = np.where(ok, tc - tc.sum(0) / n, 0)
        r = (zc * tc).sum(0) / np.sqrt((zc ** 2).sum(0) * (tc ** 2).sum(0))
        male = ok & (sex == 1)
        other = ok & (sex == 0)
        diff = (np.where(male, z, 0).sum(0) / male.sum(0)
                - np.where(other, z, 0).sum(0) / other.sum(0))
    return r, diff, n


def permuted(z, thickness, sex, seed=196):
    """Same statistics with an independent participant permutation per column."""
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random(z.shape), axis=0)
    return column_statistics(np.take_along_axis(z, order, axis=0), thickness, sex)


def summarize(values, reference, label, extra=None):
    v, p = values[np.isfinite(values)], reference[np.isfinite(reference)]
    row = {"statistic": label, "nodes": len(v), "mean": v.mean(), "sd": v.std(ddof=1),
           "q025": np.quantile(v, .025), "q975": np.quantile(v, .975),
           "noise_sd_permutation": p.std(ddof=1),
           "var_ratio_to_noise": v.var(ddof=1) / p.var(ddof=1)}
    return {**row, **(extra or {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    source = ROOT / SOURCE
    shards = sorted((source / "shards").glob("[0-9][0-9].npz"))
    ids, nodes, _, x, _, _, paths, metadata = inputs(smoke)
    if len(shards) != len(ids):
        raise ValueError(f"Expected {len(ids)} shards in {source}")
    for i, path in enumerate(shards):
        with np.load(path, allow_pickle=False) as data:
            if data["subject"].item() != ids[i]:
                raise ValueError("Shard order differs from the young roster")
    metadata = metadata.iloc[nodes].reset_index(drop=True)
    z = band_z(shards, nodes, MODELS)                     # participants, model, node, band
    thickness = np.broadcast_to(x[:, :, 2, None], z[:, 0].shape)
    sex = np.broadcast_to(x[:, :, 1, None], z[:, 0].shape)
    n_subjects = len(ids)

    curvature = np.empty(len(metadata))
    hops = np.empty(len(metadata))
    coordinates = {}
    full = pd.read_csv(base.FIGURE6_ROOT / "ico4_node_metadata.csv")
    for hemi in ("lh", "rh"):
        vertices, faces = fs.read_geometry(SURF / f"{hemi}.white")
        coordinates[hemi] = vertices
        mask = metadata.hemisphere.eq(hemi).to_numpy()
        ids_h = metadata.loc[mask, "ico_node_id"].to_numpy(int)
        formal = full.loc[full.hemisphere.eq(hemi), "ico_node_id"].to_numpy(int)
        ring = pd.Series(mask_rings(faces, formal, len(vertices)), index=formal)
        curvature[mask] = fs.read_morph_data(SURF / f"{hemi}.curv")[ids_h]
        hops[mask] = ring.loc[ids_h].to_numpy()
    strata = {
        "mean_curvature_quartile": np.asarray(pd.qcut(curvature, 4, labels=[
            "Q1_most_negative", "Q2", "Q3", "Q4_most_positive"]), dtype=str)
        if len(curvature) >= 4 else np.full(len(curvature), "all"),
        "mask_edge_distance": ring_group(hops),
    }

    out = ROOT / ("slope_bias_smoke" if smoke else "slope_bias")
    out.mkdir(parents=True, exist_ok=True)
    node_table = metadata[["node_index", "hemisphere", "ico_node_id", "dk_label_name"]].copy()
    node_table["mean_curvature"] = curvature
    node_table["mask_hops"] = hops
    summary, stratified = [], []
    maps = {}
    r_threshold = 2 / np.sqrt(n_subjects)
    for j, model in enumerate(MODELS):  # positions in the loaded array
        zm = z[:, j].reshape(n_subjects, -1)
        shape = z.shape[2:]
        r, diff, n = (a.reshape(shape) for a in column_statistics(
            zm, thickness.reshape(n_subjects, -1), sex.reshape(n_subjects, -1)))
        rp, diffp, _ = (a.reshape(shape) for a in permuted(
            zm, thickness.reshape(n_subjects, -1), sex.reshape(n_subjects, -1)))
        for b, band in enumerate(BANDS):
            node_table[f"r_thick_{model}_{band}"] = r[:, b]
            node_table[f"sex_diff_{model}_{band}"] = diff[:, b]
            maps[(model, band, "r_thick")] = r[:, b]
            maps[(model, band, "sex_diff")] = diff[:, b]
            common = {"model": model, "band": band}
            summary.append(summarize(r[:, b], rp[:, b], "r_thick", {
                **common, "noise_sd_analytic": 1 / np.sqrt(np.nanmedian(n[:, b]) - 1),
                "frac_abs_gt_2_over_sqrt_n": np.nanmean(np.abs(r[:, b]) > r_threshold),
                "frac_noise_abs_gt_2_over_sqrt_n": np.nanmean(np.abs(rp[:, b]) > r_threshold)}))
            summary.append(summarize(diff[:, b], diffp[:, b], "sex_diff", common))
            for name, labels in strata.items():
                for stat, values in (("r_thick", r[:, b]), ("sex_diff", diff[:, b])):
                    frame = pd.DataFrame({"level": labels, "v": values}).dropna()
                    for level, g in frame.groupby("level"):
                        stratified.append((name, level, band, model, stat, len(g), g.v.mean(), g.v.std(ddof=1)))
    cols = ["model", "band", "statistic", "nodes", "mean", "sd", "q025", "q975",
            "noise_sd_permutation", "noise_sd_analytic", "var_ratio_to_noise",
            "frac_abs_gt_2_over_sqrt_n", "frac_noise_abs_gt_2_over_sqrt_n"]
    pd.DataFrame(summary).reindex(columns=cols).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(stratified, columns=["stratifier", "level", "band", "model", "statistic",
                                      "nodes", "mean", "sd"]).to_csv(out / "stratified.csv", index=False)
    node_table.to_csv(out / "node_statistics.csv", index=False)

    for stat, limit in (("r_thick", 0.6), ("sex_diff", 1.0)):
        fig, axes = plt.subplots(len(BANDS), 2 * len(MODELS), figsize=(6 * len(MODELS), 10.5),
                                 constrained_layout=True)
        for i, band in enumerate(BANDS):
            for j, model in enumerate(MODELS):
                for k, (hemi, vertices) in enumerate(coordinates.items()):
                    ax = axes[i, 2 * j + k]
                    ax.scatter(vertices[:, 1], vertices[:, 2], color="0.88", s=2)
                    mask = metadata.hemisphere.eq(hemi).to_numpy()
                    xyz = vertices[metadata.loc[mask, "ico_node_id"].to_numpy(int)]
                    art = ax.scatter(xyz[:, 1], xyz[:, 2], c=maps[(model, band, stat)][mask],
                                     cmap="coolwarm", vmin=-limit, vmax=limit, s=6)
                    ax.set(title=f"{band} | {model} | {hemi}", aspect="equal")
                    ax.axis("off")
            fig.colorbar(art, ax=axes[i], label=stat)
        fig.suptitle(f"Young-control nested LOO z: {stat} across participants")
        fig.savefig(out / f"{stat}_maps.png", dpi=160)
        plt.close(fig)

    used = [*shards, source / "run_metadata.json", *paths]
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in dict.fromkeys(used)],
        "parameters": {"mode": args.mode, "source": SOURCE, "models": MODELS, "nodes": len(nodes),
                       "unit": "node x depth band; participant band-mean LOO z",
                       "noise": "one participant permutation per node and band, seed 196",
                       "r_threshold": r_threshold},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "nibabel", "matplotlib")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
