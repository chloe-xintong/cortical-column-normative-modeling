"""Gaussian cortical-profile fitting and ico4 spatial pooling primitives."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

import nibabel
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import dijkstra
from scipy.special import digamma, polygamma
from scipy.stats import chi2, norm, t

from analysis_results.figure6_new import run_young_reference as base, warped_delta


@dataclass(frozen=True)
class LocalFit:
    beta: np.ndarray               # nodes, fitted components, predictors
    variance: np.ndarray           # nodes, fitted components
    gram_inverse: np.ndarray       # nodes, fitted components, predictors, predictors
    df: np.ndarray                 # nodes, fitted components
    scale: str
    basis: np.ndarray | None = None
    remainder_variance: np.ndarray | None = None
    # Covariate centre per node and fitted component (column 0 is zero). When
    # set, beta[..., 0] is the training mean of the response and gram_inverse
    # refers to the centred design.
    center: np.ndarray | None = None


def edge_graph(edges, coordinates, hemispheres):
    """Use the induced valid-node edge graph, without paths across masked gaps."""
    edges = np.asarray(edges, dtype=int)
    coordinates = np.asarray(coordinates, dtype=float)
    hemispheres = np.asarray(hemispheres)
    n = len(hemispheres)
    if coordinates.shape != (n, 3) or not np.isfinite(coordinates).all():
        raise ValueError("Expected one finite 3D coordinate per node")
    if edges.ndim != 2 or edges.shape[1] != 2 or (edges < 0).any() or (edges >= n).any():
        raise ValueError("Invalid ico4 edge indices")
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    u, v = edges.T
    if np.any(hemispheres[u] != hemispheres[v]):
        raise ValueError("The spatial graph contains a cross-hemisphere edge")
    length = np.linalg.norm(coordinates[u] - coordinates[v], axis=1)
    if (length <= 0).any():
        raise ValueError("Nonpositive white-surface edge length")
    return csr_matrix((np.r_[length, length], (np.r_[u, v], np.r_[v, u])), shape=(n, n))


def white_surface_graph(nodes, edges_path, surfaces):
    """Map formal node indices to fsaverage4 white coordinates by ico_node_id."""
    nodes = nodes.sort_values("node_index").reset_index(drop=True)
    if not np.array_equal(nodes.node_index, np.arange(len(nodes))):
        raise ValueError("Expected contiguous formal ico4 node order")
    if set(nodes.hemisphere) != set(surfaces):
        raise ValueError("White surface inputs do not cover the node hemispheres")
    coordinates = np.empty((len(nodes), 3))
    for hemi, surface in surfaces.items():
        vertices, _ = nibabel.freesurfer.read_geometry(surface)
        mask = nodes.hemisphere.eq(hemi)
        indices = nodes.loc[mask, "ico_node_id"].to_numpy(int)
        if (indices < 0).any() or (indices >= len(vertices)).any() or len(set(indices)) != len(indices):
            raise ValueError(f"Invalid {hemi} ico4 vertex mapping")
        coordinates[mask] = vertices[indices]
    with np.load(edges_path, allow_pickle=False) as data:
        if int(data["n_nodes"]) != len(nodes):
            raise ValueError("Spatial edges do not match the node count")
        edges = np.column_stack([data["spatial_u"], data["spatial_v"]])
    return edge_graph(edges, coordinates, nodes.hemisphere)


def geodesic_distances(graph, sources, limit=np.inf):
    return dijkstra(graph, directed=False, indices=np.atleast_1d(sources), limit=limit)


def kernel_weights(graph, bandwidth, sources=None, chunk_size=128):
    """Construct sparse Gaussian kernel rows, cut at three bandwidths."""
    if bandwidth < 0 or not np.isfinite(bandwidth) or chunk_size < 1:
        raise ValueError("Invalid bandwidth or chunk size")
    n = graph.shape[0]
    sources = np.arange(n) if sources is None else np.atleast_1d(sources)
    if not len(sources):
        return csr_matrix((0, n))
    if bandwidth == 0:
        return eye(n, format="csr")[sources]
    output_rows, output_columns, weights = [], [], []
    for start in range(0, len(sources), chunk_size):
        distances = geodesic_distances(graph, sources[start:start + chunk_size], 3 * bandwidth)
        row, col = np.where(np.isfinite(distances))
        output_rows.append(row + start)
        output_columns.append(col)
        weights.append(np.exp(-0.5 * (distances[row, col] / bandwidth) ** 2))
    return csr_matrix(
        (np.concatenate(weights), (np.concatenate(output_rows), np.concatenate(output_columns))),
        shape=(len(sources), n),
    )


def transform_profiles(md, scale):
    """Invalid log inputs are missing; raw inputs preserve any finite value."""
    md = np.asarray(md, dtype=float)
    if scale == "raw":
        return md
    if scale != "log":
        raise ValueError("Scale must be raw or log")
    return np.log(np.where(md > 0, md, np.nan))


def project_profiles(profiles, basis):
    basis = np.asarray(basis, dtype=float)
    if (basis.ndim != 2 or basis.shape[0] != profiles.shape[-1] or not basis.shape[1]
            or not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10, rtol=0)):
        raise ValueError("Basis must have one or more orthonormal depth vectors as columns")
    scores = profiles @ basis
    return scores, profiles - scores @ basis.T


def fit_profiles(md, design, scale="raw", basis=None, min_n=10, centered=False):
    """Fit local OLS from participant x node x depth MD and aligned covariates.

    With centered=True, covariates other than the intercept are centred on the
    mean of the training rows used at each node and component, so the
    intercept equals the local response mean. Predictions are unchanged.
    """
    y = transform_profiles(md, scale)
    x = np.asarray(design, dtype=float)
    if y.ndim != 3 or x.ndim != 3 or x.shape[:2] != y.shape[:2]:
        raise ValueError("Expected aligned participant x node arrays")
    _, nodes, depths = y.shape
    p = x.shape[-1]
    if basis is not None:
        basis = np.asarray(basis, dtype=float)
        y, remainder = project_profiles(y, basis)
        residual_variance = np.full((nodes, depths), np.nan)
    else:
        remainder = residual_variance = None
    features = y.shape[-1]
    beta = np.full((nodes, features, p), np.nan)
    variance = np.full((nodes, features), np.nan)
    gram_inverse = np.full((nodes, features, p, p), np.nan)
    df = np.full((nodes, features), np.nan)
    center = np.zeros((nodes, features, p)) if centered else None
    for node in range(nodes):
        xn = x[:, node]
        valid_x = np.isfinite(xn).all(axis=1)
        for j in range(features):
            valid = valid_x & np.isfinite(y[:, node, j])
            if valid.sum() < max(min_n, p + 1):
                continue
            xx, yy = xn[valid], y[valid, node, j]
            if np.linalg.matrix_rank(xx) != p:
                continue
            if centered:
                center[node, j, 1:] = xx[:, 1:].mean(axis=0)
                xx = xx - center[node, j]
            inverse = np.linalg.pinv(xx)
            coefficients = inverse @ yy
            res = yy - xx @ coefficients
            residual_df = len(xx) - p
            beta[node, j] = coefficients
            variance[node, j] = res @ res / residual_df
            gram_inverse[node, j] = inverse @ inverse.T
            df[node, j] = residual_df
            if j == 0 and remainder is not None:
                if features == depths:
                    residual_variance[node] = 0.
                else:
                    rem = remainder[valid, node]
                    rem_resid = rem - xx @ (inverse @ rem)
                    residual_variance[node] = np.square(rem_resid).sum(axis=0) / residual_df
    return LocalFit(beta, variance, gram_inverse, df, scale, basis, residual_variance, center)


def precision_weighted(weights, values, precision):
    """Pool independently for each coefficient or feature with finite support."""
    valid = np.isfinite(values) & np.isfinite(precision) & (precision > 0)
    shape = values.shape
    precision = np.where(valid, precision, 0).reshape(shape[0], -1)
    numerator = weights @ (np.where(valid, values, 0).reshape(shape[0], -1) * precision)
    denominator = weights @ precision
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=denominator > 0).reshape(shape)


VARIANCE_CORRECTIONS = ("digamma", "none")


def log_variance_bias(df):
    """E[log s^2] - log sigma^2 for Gaussian residual variance with df degrees of freedom."""
    return digamma(df / 2) - np.log(df / 2)


def pool_fit(fit, graph, bandwidth, pool_intercept=False, variance_correction="digamma"):
    """Kernel-weight local slopes and log variances, preserving unfit locations."""
    if bandwidth == 0:
        return fit
    return pool_with_weights(fit, kernel_weights(graph, bandwidth), pool_intercept,
                             variance_correction)


def pool_with_weights(fit, weights, pool_intercept=False, variance_correction="digamma"):
    """Pool on kernel rows restricted to fitted nodes, without rerouting paths.

    Centred fits: an unpooled intercept is the local mean; a pooled intercept is
    the kernel-weighted (not precision-weighted) mean of neighbouring local
    means. Uncentred fits keep the original behaviour (local intercept, or
    precision-weighted pooling of the thickness-zero intercept).
    variance_correction="digamma" removes the log s^2 bias before exponentiating
    (the full-pooling limit); "none" is the original estimator.
    """
    if variance_correction not in VARIANCE_CORRECTIONS:
        raise ValueError(f"variance_correction must be one of {VARIANCE_CORRECTIONS}")
    n = len(fit.beta)
    if weights.shape != (n, n):
        raise ValueError("Kernel does not align with fitted nodes")
    centered = fit.center is not None
    start = 0 if pool_intercept and not centered else 1
    beta = fit.beta.copy()
    se2 = fit.variance[..., None] * np.diagonal(fit.gram_inverse, axis1=-2, axis2=-1)
    bias = log_variance_bias(fit.df) if variance_correction == "digamma" else np.zeros_like(fit.df)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta[..., start:] = precision_weighted(
            weights, fit.beta[..., start:], 1 / se2[..., start:]
        )
        if pool_intercept and centered:
            means = fit.beta[..., 0]
            beta[..., 0] = precision_weighted(weights, means, np.isfinite(means).astype(float))
        # Under Gaussian OLS, var(log s^2) is trigamma(df / 2).
        precision = 1 / polygamma(1, fit.df / 2)
        variance = np.exp(precision_weighted(weights, np.log(fit.variance) - bias, precision))
        rem = fit.remainder_variance
        if rem is not None and fit.basis.shape[1] < fit.basis.shape[0]:
            rem = np.exp(precision_weighted(weights, np.log(rem) - bias[:, :1], np.broadcast_to(
                precision[:, :1], rem.shape
            )))
            rem = np.where(fit.remainder_variance == 0, 0, rem)
            rem = np.where(np.isfinite(fit.remainder_variance), rem, np.nan)
    beta = np.where(np.isfinite(fit.beta), beta, np.nan)
    variance = np.where(np.isfinite(fit.variance), variance, np.nan)
    return replace(fit, beta=beta, variance=variance, remainder_variance=rem)


def component_design(fit, design):
    """Participant x node x component design in the fit's (possibly centred) coordinates."""
    x = np.asarray(design, dtype=float)
    if fit.center is None:
        return x[:, :, None, :]
    return x[:, :, None, :] - fit.center[None]


def predict_depths(fit, design):
    """Return fitted-scale location, predictive t scale squared, and local df."""
    x = component_design(fit, design)
    location = np.einsum("snkp,nkp->snk", x, fit.beta)
    leverage = np.einsum("snkp,nkpq,snkq->snk", x, fit.gram_inverse, x)
    scale2 = fit.variance[None] * (1 + leverage)
    if fit.basis is None:
        return location, scale2, fit.df
    depth_location = location @ fit.basis.T
    depth_scale2 = scale2 @ np.square(fit.basis.T)
    depth_scale2 += fit.remainder_variance[None] * (1 + leverage[..., :1])
    depth_df = np.broadcast_to(fit.df[:, :1], depth_location.shape[1:])
    return depth_location, depth_scale2, depth_df


def depth_logpdf(md, fit, design):
    """Return comparable original-MD pointwise log densities."""
    y = transform_profiles(md, fit.scale)
    location, scale2, df = predict_depths(fit, design)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.sqrt(scale2)
        logpdf = t.logpdf((y - location) / scale, df) - np.log(scale)
    return logpdf - y if fit.scale == "log" else logpdf


def column_deviation(md, fit, design):
    """Return component Mahalanobis D² and its reference chi-square z."""
    if fit.basis is None:
        raise ValueError("Column deviation requires a PCA model")
    y, _ = project_profiles(transform_profiles(md, fit.scale), fit.basis)
    x = component_design(fit, design)
    mean = np.einsum("snkp,nkp->snk", x, fit.beta)
    h = np.einsum("snkp,nkpq,snkq->snk", x, fit.gram_inverse, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (np.square(y - mean) / (fit.variance * (1 + h))).sum(axis=-1)
    k = fit.basis.shape[1]
    probability = chi2.sf(distance, df=k)
    return distance, norm.isf(probability)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke"], default="smoke")
    args = parser.parse_args()
    started = time.time()
    out_root = base.REPO / "analysis_results/figure6_modeling/outputs"
    task0 = out_root / "task0"
    # Reuse verified task 0 input paths, including the legacy edge directory.
    metadata_path = task0 / "run_metadata.json"
    with metadata_path.open() as stream:
        inputs = json.load(stream)["inputs"]
    edges = Path(inputs["Spatial edges"]["path"])
    edge_index = edges.with_name("plateau_feature_index.csv")
    surfaces = {hemi: Path(inputs[f"{hemi} white surface"]["path"]) for hemi in ("lh", "rh")}
    basis_path = task0 / "fig3_pca_loadings.npy"
    basis = np.load(basis_path, allow_pickle=False)
    node_path = base.FIGURE6_ROOT / "ico4_node_metadata.csv"
    smoke_path = base.FIGURE6_ROOT / "smoke_nodes.csv"
    metadata = pd.read_csv(node_path)
    keys = ["hemisphere", "ico_node_id"]
    expected = pd.read_csv(edge_index).sort_values("node_order")[keys].reset_index(drop=True)
    if not expected.equals(metadata.sort_values("node_index")[keys].reset_index(drop=True)):
        raise ValueError("Spatial edges and thickness/MD arrays use different ico4 vertex orders")
    graph = white_surface_graph(metadata, edges, surfaces)
    young, _, _, md, thick, _, _ = warped_delta.inputs()
    rows = young.matrix_row_index.to_numpy(int)
    seeds = pd.read_csv(smoke_path).node_index.unique()[:4]
    # Exercise actual pooling within nearby nodes from a single component.
    distances = geodesic_distances(graph, seeds)
    nodes = np.argsort(distances[0])[:4]
    neighbourhood = kernel_weights(graph, 8., nodes)[:, nodes]
    block = md.reshape(len(md), base.N_NODES, base.N_DEPTHS)[rows[:, None], nodes]
    design = np.stack(np.broadcast_arrays(
        np.ones((len(rows), 1)), young.SUBJECT_SEX.eq(2).to_numpy()[:, None],
        thick[rows[:, None], nodes],
    ), axis=-1)
    results = []
    for scale in ("raw", "log"):
        local = fit_profiles(block, design, scale)
        pca = fit_profiles(block, design, scale, basis)
        ordinary = predict_depths(local, design)
        rebuilt = predict_depths(pca, design)
        for a, b in zip(ordinary, predict_depths(pool_fit(local, graph, 0), design), strict=True):
            np.testing.assert_array_equal(a, b)
        # Positionwise OLS and PCA may have distinct masks for incomplete profiles.
        complete_block = np.where(np.isfinite(block).all(axis=-1, keepdims=True), block, np.nan)
        complete = predict_depths(fit_profiles(complete_block, design, scale), design)
        np.testing.assert_allclose(complete[0], rebuilt[0], atol=1e-10, rtol=0)
        error = np.nanmax(np.abs(complete[0] - rebuilt[0]))
        truncated_basis = np.column_stack((np.full(21, 1 / np.sqrt(21)), basis[:, :3]))
        truncated = fit_profiles(block, design, scale, truncated_basis)
        truncated_prediction = predict_depths(truncated, design)
        # Positive bandwidth uses the four nearest fitted nodes on the actual graph.
        pooled = pool_with_weights(local, neighbourhood)
        results.append({
            "scale": scale, "b0_exact": True, "basis21_max_location_error": float(error),
            "nodes": nodes.tolist(), "kernel_off_diagonal_count": int(neighbourhood.nnz - len(nodes)),
            "max_pooled_beta_change": float(np.nanmax(np.abs(pooled.beta - local.beta))),
            "truncated_finite_predictions": int(np.isfinite(truncated_prediction[0]).sum()),
        })
    out = out_root / "task4_smoke"
    out.mkdir(parents=True, exist_ok=True)
    base.write_json(out / "checks.json", results)
    recorded = [metadata_path, basis_path, node_path, smoke_path, edges, edge_index, *surfaces.values()]
    recorded.extend(base.FIGURE7_ROOT / "inputs" / name for name in (
        "X_figure7_ico4_md.npy", "X_figure7_local_freesurfer_thickness.npy",
    ))
    recorded.append(base.FIGURE6_ROOT / "ico4_node_depth_metadata.csv")
    recorded.extend(Path(inputs[name]["path"]) for name in (
        "MD", "Thickness", "Subject order", "Final roster", "Cohort flow",
    ))
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": {str(path): base.sha256(path) for path in recorded},
        "parameters": {"mode": args.mode, "bandwidth_mm": 8., "scales": ["raw", "log"]},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "nibabel": nibabel.__version__, "pandas": pd.__version__},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
