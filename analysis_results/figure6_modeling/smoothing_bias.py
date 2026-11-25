"""R6 smoothing-bias check: node-level mean young-control LOO z under M00 and M01.

Reads the frozen Task 4 log-scale nested LOO shards. No model is refitted.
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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
SURF = Path("/home/apps/freesurfer/subjects/fsaverage4/surf")
MODELS = {"M00": 0, "M01": 1}
BANDS = {**base.DEPTH_BANDS, "all": tuple(range(21))}
N_YOUNG = 37
Z_LIMIT = 0.5
NODE_FRACTION = 0.01
EXCESS_VARIANCE = 0.25 / N_YOUNG


def mask_rings(faces, formal_vertices, n_vertices):
    """Hop distance from each formal vertex to the nearest nonformal mesh vertex."""
    faces = np.asarray(faces, dtype=int)
    u = np.r_[faces[:, 0], faces[:, 1], faces[:, 2]]
    v = np.r_[faces[:, 1], faces[:, 2], faces[:, 0]]
    graph = csr_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(n_vertices,) * 2)
    graph.data[:] = 1
    outside = np.setdiff1d(np.arange(n_vertices), formal_vertices)
    if not len(outside):
        return np.full(len(formal_vertices), np.inf)
    hops = dijkstra(graph, directed=False, indices=outside, unweighted=True, min_only=True)
    return hops[np.asarray(formal_vertices, dtype=int)]


def ring_group(hops):
    return np.select([hops == 1, hops == 2], ["ring1", "ring2"], "ring3plus")


def node_means(shards, nodes):
    """Mean LOO z over participants for each model, node and depth."""
    total = np.zeros((len(MODELS), len(nodes), 21))
    count = np.zeros_like(total)
    for path in shards:
        with np.load(path, allow_pickle=False) as data:
            z = data["z"][list(MODELS.values())][:, nodes]
        finite = np.isfinite(z)
        total += np.where(finite, z, 0)
        count += finite
    with np.errstate(invalid="ignore"):
        return total / count, count


def band_means(depth_mean):
    """Average participant-mean z within depth bands (nanmean over depths)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {band: np.nanmean(depth_mean[..., list(d)], axis=-1) for band, d in BANDS.items()}


def r6_summary(zbar):
    """Per-band R6 quantities from model x node mean z."""
    rows = []
    for band, values in zbar.items():
        m00, m01 = (values[MODELS[m]] for m in ("M00", "M01"))
        ok = np.isfinite(m00) & np.isfinite(m01)
        var00, var01 = np.var(m00[ok], ddof=1), np.var(m01[ok], ddof=1)
        frac = {m: np.mean(np.abs(values[MODELS[m]][ok]) > Z_LIMIT) for m in MODELS}
        rows.append({
            "band": band, "nodes": int(ok.sum()),
            "sd_zbar_M00": np.sqrt(var00), "sd_zbar_M01": np.sqrt(var01),
            "var_zbar_M00": var00, "var_zbar_M01": var01, "excess_var_M01_minus_M00": var01 - var00,
            "excess_var_threshold": EXCESS_VARIANCE,
            "frac_abs_gt_0.5_M00": frac["M00"], "frac_abs_gt_0.5_M01": frac["M01"],
            "mean_zbar_M00": m00[ok].mean(), "mean_zbar_M01": m01[ok].mean(),
            "r6_triggered": bool(frac["M01"] > NODE_FRACTION or var01 - var00 > EXCESS_VARIANCE),
        })
    return pd.DataFrame(rows)


def stratified(zbar, strata):
    rows = []
    for name, labels in strata.items():
        for band, values in zbar.items():
            for model, j in MODELS.items():
                frame = pd.DataFrame({"level": labels, "zbar": values[j]}).dropna()
                for level, g in frame.groupby("level", sort=True):
                    rows.append((name, level, band, model, len(g), g.zbar.mean(), g.zbar.std(ddof=1),
                                 np.mean(np.abs(g.zbar) > Z_LIMIT)))
    return pd.DataFrame(rows, columns=["stratifier", "level", "band", "model", "nodes",
                                       "mean_zbar", "sd_zbar", "frac_abs_gt_0.5"])


def draw_maps(zbar, metadata, coordinates, path):
    fig, axes = plt.subplots(4, 4, figsize=(12, 10.5), constrained_layout=True)
    for i, band in enumerate(BANDS):
        for j, model in enumerate(MODELS):
            for k, (hemi, vertices) in enumerate(coordinates.items()):
                ax = axes[i, 2 * j + k]
                ax.scatter(vertices[:, 1], vertices[:, 2], color="0.88", s=2)
                mask = metadata.hemisphere.eq(hemi).to_numpy()
                xyz = vertices[metadata.loc[mask, "ico_node_id"].to_numpy(int)]
                art = ax.scatter(xyz[:, 1], xyz[:, 2], c=zbar[band][MODELS[model]][mask],
                                 cmap="coolwarm", vmin=-Z_LIMIT, vmax=Z_LIMIT, s=6)
                ax.set(title=f"{band} | {model} | {hemi}", aspect="equal")
                ax.axis("off")
        fig.colorbar(art, ax=axes[i], label="mean LOO z")
    fig.suptitle("Young-control nested LOO: node mean z (colour clipped at ±0.5)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    source = ROOT / "task4_log"
    shards = sorted((source / "shards").glob("[0-9][0-9].npz"))
    if len(shards) != N_YOUNG:
        raise ValueError(f"Expected {N_YOUNG} outer-fold shards, found {len(shards)}")
    metadata_path = base.FIGURE6_ROOT / "ico4_node_metadata.csv"
    metadata = pd.read_csv(metadata_path).sort_values("node_index").reset_index(drop=True)
    if smoke:
        smoke_path = base.FIGURE6_ROOT / "smoke_nodes.csv"
        nodes = pd.read_csv(smoke_path).node_index.unique()[:4]
    else:
        nodes = metadata.node_index.to_numpy()
    metadata = metadata.iloc[nodes].reset_index(drop=True)
    depth_mean, count = node_means(shards, nodes)
    zbar = band_means(depth_mean)

    curvature = np.empty(len(metadata))
    hops = np.empty(len(metadata))
    coordinates = {}
    full_meta = pd.read_csv(metadata_path)
    surf_paths = []
    for hemi in ("lh", "rh"):
        vertices, faces = fs.read_geometry(SURF / f"{hemi}.white")
        curv = fs.read_morph_data(SURF / f"{hemi}.curv")
        surf_paths += [SURF / f"{hemi}.white", SURF / f"{hemi}.curv"]
        coordinates[hemi] = vertices
        mask = metadata.hemisphere.eq(hemi).to_numpy()
        ids = metadata.loc[mask, "ico_node_id"].to_numpy(int)
        formal = full_meta.loc[full_meta.hemisphere.eq(hemi), "ico_node_id"].to_numpy(int)
        ring = pd.Series(mask_rings(faces, formal, len(vertices)), index=formal)
        curvature[mask] = curv[ids]
        hops[mask] = ring.loc[ids].to_numpy()
    quartile = pd.qcut(curvature, 4, labels=["Q1_most_negative", "Q2", "Q3", "Q4_most_positive"]) \
        if len(curvature) >= 4 else np.full(len(curvature), "all")
    strata = {
        "dk_region": metadata.dk_label_name.to_numpy(),
        "mean_curvature_quartile": np.asarray(quartile, dtype=str),
        "mask_edge_distance": ring_group(hops),
        "hemisphere": metadata.hemisphere.to_numpy(),
    }

    out = ROOT / ("smoothing_bias_smoke" if smoke else "smoothing_bias")
    out.mkdir(parents=True, exist_ok=True)
    node_table = metadata[["node_index", "hemisphere", "ico_node_id", "dk_label_name"]].copy()
    node_table["mean_curvature"] = curvature
    node_table["mask_hops"] = hops
    for band, values in zbar.items():
        for model, j in MODELS.items():
            node_table[f"zbar_{model}_{band}"] = values[j]
    node_table["min_participants"] = count.min(axis=(0, 2)).astype(int)
    node_table.to_csv(out / "node_zbar.csv", index=False)
    np.save(out / "depth_zbar.npy", depth_mean)
    summary = r6_summary(zbar)
    summary.to_csv(out / "r6_summary.csv", index=False)
    stratified(zbar, strata).to_csv(out / "stratified_zbar.csv", index=False)
    draw_maps(zbar, metadata, coordinates, out / "zbar_maps.png")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3), constrained_layout=True)
    for ax, (band, values) in zip(axes, zbar.items()):
        for model, j in MODELS.items():
            ax.hist(values[j][np.isfinite(values[j])], bins=60, histtype="step", label=model)
        ax.axvline(-Z_LIMIT, color="0.5", ls=":")
        ax.axvline(Z_LIMIT, color="0.5", ls=":")
        ax.set(title=band, xlabel="node mean LOO z")
    axes[0].legend()
    fig.savefig(out / "zbar_histograms.png", dpi=160)
    plt.close(fig)

    paths = [*shards, source / "run_metadata.json", source / "selected_bandwidths.csv",
             metadata_path, *surf_paths]
    if smoke:
        paths.append(smoke_path)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in paths],
        "parameters": {"mode": args.mode, "nodes": len(nodes), "models": MODELS,
                       "z_limit": Z_LIMIT, "node_fraction": NODE_FRACTION,
                       "excess_variance_threshold": EXCESS_VARIANCE,
                       "unit": "node x depth band; band z-bar is the mean of depthwise participant means",
                       "curvature": "fsaverage4 ?h.curv at ico_node_id (graph convention of task4.py)",
                       "mask_rings": "hop distance on full fsaverage4 mesh to nearest nonformal vertex"},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "nibabel", "matplotlib")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
