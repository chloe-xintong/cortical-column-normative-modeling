"""Measure young-reference residual dimension on both Gaussian scales."""
import argparse
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
SCALES = ("raw", "log")


def fixed_basis(loadings):
    if loadings.shape != (21, 21):
        raise ValueError("Expected 21 depths and 21 Figure 3 loading vectors")
    basis = np.column_stack([np.ones(21) / np.sqrt(21), loadings[:, :3]])
    np.testing.assert_allclose(basis.T @ basis, np.eye(4), atol=1e-8, rtol=0)
    return basis


def residual_profiles(md, sex, thickness, scale):
    """Fit the same complete-profile participants at every depth of a node."""
    if scale not in SCALES:
        raise ValueError(f"Unknown scale: {scale}")
    valid = np.isfinite(md).all(axis=1) & np.isfinite(thickness) & np.isfinite(sex)
    if scale == "log":
        valid &= (md > 0).all(axis=1)
    result = np.full(md.shape, np.nan)
    if valid.sum() < 10:
        return result
    y = md[valid].astype(float)
    if scale == "log":
        y = np.log(y)
    design = np.column_stack([np.ones(len(y)), sex[valid], thickness[valid]])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank == design.shape[1]:
        result[valid] = y - design @ beta
    return result


def equally_weighted_covariance(profiles):
    """Pool nodes with equal total weight for each well-observed participant."""
    valid = np.isfinite(profiles).all(axis=-1)
    counts = valid.sum(axis=1)
    if not counts.any():
        raise ValueError("No residual profiles for PCA")
    weights = np.divide(valid, counts[:, None], out=np.zeros(valid.shape), where=counts[:, None] > 0)
    weights /= np.count_nonzero(counts)
    clean = np.where(valid[..., None], profiles, 0)
    mean = np.einsum("sn,snd->d", weights, clean)
    covariance = np.einsum("sn,snd,sne->de", weights, clean, clean) - np.outer(mean, mean)
    return (covariance + covariance.T) / 2


def diagnostics(profiles, basis, nodes):
    covariance = equally_weighted_covariance(profiles)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    pca = vectors[:, -1:-5:-1]
    total = np.trace(covariance)
    if total <= 0:
        raise ValueError("Residual covariance has no variation")
    fixed_fraction = np.diag(basis.T @ covariance @ basis) / total
    pca_fraction = eigenvalues[-1:-5:-1] / total
    ratio = fixed_fraction.sum() / pca_fraction.sum()
    summary = {
        "fig3_total_fraction": float(fixed_fraction.sum()),
        "residual_pca_total_fraction": float(pca_fraction.sum()),
        "fig3_relative_efficiency": float(ratio),
        "r2_recommendation": "fig3_basis" if ratio >= 0.95 else "residual_pca",
        "n_participants": int(np.isfinite(profiles).all(axis=-1).any(axis=1).sum()),
    }
    components = pd.DataFrame(
        {"component": range(4), "fig3_basis_fraction": fixed_fraction,
         "residual_pca_fraction": pca_fraction}
    )
    rows, correlations = [], []
    for j, node in enumerate(nodes):
        data = profiles[:, j, :]
        valid = data[np.isfinite(data).all(axis=1)]
        if len(valid) < 2:
            rows.append([node, len(valid), np.nan, np.nan])
            continue
        data = valid - valid.mean(axis=0)
        node_total = np.square(data).sum()
        if node_total == 0:
            rows.append([node, len(valid), np.nan, np.nan])
            continue
        rows.append([node, len(valid), np.square(data @ basis).sum() / node_total,
                     np.square(data @ pca).sum() / node_total])
        gram = data.T @ data
        denom = np.sqrt(np.outer(np.diag(gram), np.diag(gram)))
        correlations.append(np.divide(gram, denom, out=np.full_like(gram, np.nan), where=denom > 0))
    if not correlations:
        raise ValueError("No nodes with residual correlations")
    stack = np.stack(correlations)
    support = np.isfinite(stack).sum(axis=0)
    corr = np.divide(np.nansum(stack, axis=0), support, out=np.full((21, 21), np.nan), where=support > 0)
    node_table = pd.DataFrame(rows, columns=[
        "node_index", "complete_participants", "fig3_basis_fraction", "residual_pca_fraction",
    ])
    angles = np.sort(np.degrees(subspace_angles(basis, pca)))
    summary["n_nodes"] = int(node_table.fig3_basis_fraction.notna().sum())
    return summary, components, node_table, angles, corr, pca


def save_heatmap(corr, path, scale):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", interpolation="nearest")
    ax.set(xlabel="Depth (0 = pial)", ylabel="Depth (0 = pial)",
           title=f"Residual depth correlation ({scale} MD)")
    fig.colorbar(image, ax=ax, label="Mean node-wise Pearson r")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--fig3-loadings", type=Path, default=ROOT / "task0/fig3_pca_loadings.npy")
    args = parser.parse_args()
    started = time.time()
    out = ROOT / ("task3" if args.mode == "full" else "task3_smoke")
    out.mkdir(parents=True, exist_ok=True)
    young, _, _, md, thickness, _, _ = warped_delta.inputs()
    rows = young.matrix_row_index.to_numpy(int)
    sex = young.SUBJECT_SEX.eq(2).to_numpy(float)
    smoke = base.FIGURE6_ROOT / "smoke_nodes.csv"
    nodes = (pd.read_csv(smoke).node_index.unique()[:4] if args.mode == "smoke"
             else np.arange(base.N_NODES))
    basis = fixed_basis(np.load(args.fig3_loadings, allow_pickle=False))
    np.save(out / "fig3_basis.npy", basis, allow_pickle=False)
    summaries = []
    for scale in SCALES:
        profiles = np.empty((len(rows), len(nodes), 21))
        for j, node in enumerate(nodes):
            columns = slice(node * 21, (node + 1) * 21)
            profiles[:, j] = residual_profiles(md[rows, columns], sex, thickness[rows, node], scale)
        summary, components, nodes_table, angles, corr, pca = diagnostics(profiles, basis, nodes)
        summaries.append({"scale": scale, **summary})
        components.to_csv(out / f"{scale}_explained_variance.csv", index=False)
        nodes_table.to_csv(out / f"{scale}_node_explained_variance.csv", index=False)
        pd.DataFrame({"angle_deg": angles}).to_csv(out / f"{scale}_principal_angles.csv", index=False)
        pd.DataFrame(corr).to_csv(out / f"{scale}_depth_correlations.csv", index=False)
        np.save(out / f"{scale}_residual_pca_basis.npy", pca, allow_pickle=False)
        save_heatmap(corr, out / f"{scale}_depth_correlations.png", scale)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    fig7 = base.FIGURE7_ROOT / "inputs"
    paths = [args.fig3_loadings, base.FEATURE_ROOT / "matrices/X_ico4_md.npy",
             base.FEATURE_ROOT / "subject_order.csv",
             base.FIGURE6_ROOT / "inputs/X_ico4_local_freesurfer_thickness.npy",
             base.FIGURE6_ROOT / "ico4_node_metadata.csv",
             base.FIGURE6_ROOT / "ico4_node_depth_metadata.csv",
             *(fig7 / name for name in ("cohort_flow_coverage95_n313.csv", "final_analysis_roster.csv",
                 "X_figure7_ico4_md.npy", "X_figure7_local_freesurfer_thickness.npy"))]
    if args.mode == "smoke":
        paths.append(smoke)
    from importlib.metadata import version

    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "inputs": [{"path": str(path), "sha256": base.sha256(path)} for path in paths],
        "parameters": {"mode": args.mode, "scales": list(SCALES), "nodes": len(nodes),
                       "min_training_n": 10, "profile_support": "complete profile, no imputation",
                       "pca_weights": "equal total weight per participant"},
        "environment": {"python": platform.python_version(),
                        **{p: version(p) for p in ("numpy", "pandas", "scipy", "matplotlib")}},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
