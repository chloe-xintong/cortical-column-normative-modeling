"""Nested young-control LOO for the four preregistered spatial/PCA models."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.task1 import accumulate, table
from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
GRID = [(0., False)] + [(float(b), intercept) for b in (3, 5, 8, 12, 16, 24)
                       for intercept in (False, True)]
MODELS = ("M00", "M01", "M10", "M11")
# Corrected implementation only: M01u is the R6 sensitivity model (nested choice
# restricted to unpooled-intercept options); *nc reuse the chosen bandwidth
# without the log-variance correction.
EXTRA = ("M01u", "M01nc", "M11nc")
IMPLEMENTATIONS = {
    "corrected": {"centered": True, "variance_correction": "digamma"},
    "legacy": {"centered": False, "variance_correction": "none"},
    # Amendment A1 main implementation: centred, no log-variance correction.
    "a1": {"centered": True, "variance_correction": "none"},
}
OUTPUTS = {  # (smoke, full); legacy full run is frozen in task4_log
    "corrected": ("task4_nested_corrected_smoke", "task4_log_corrected"),
    "legacy": ("task4_nested_legacy_smoke", None),
    "a1": ("task4_nested_a1_smoke", "task4_log_a1"),
}


def inputs(smoke):
    manifest = ROOT / "task0/run_metadata.json"
    source = json.loads(manifest.read_text())["inputs"]
    paths = [Path(value["path"]) for value in source.values()]
    edges = Path(source["Spatial edges"]["path"])
    edge_index = edges.with_name("plateau_feature_index.csv")
    surfaces = {h: Path(source[f"{h} white surface"]["path"]) for h in ("lh", "rh")}
    metadata = base.FIGURE6_ROOT / "ico4_node_metadata.csv"
    nodes = pd.read_csv(metadata).sort_values("node_index")
    keys = ["hemisphere", "ico_node_id"]
    expected = pd.read_csv(edge_index).sort_values("node_order")[keys].reset_index(drop=True)
    if not expected.equals(nodes[keys].reset_index(drop=True)):
        raise ValueError("Graph and data node orders disagree")
    graph = task4.white_surface_graph(nodes, edges, surfaces)
    young, _, depth, md, thick, _, _ = warped_delta.inputs()
    rows = young.matrix_row_index.to_numpy(int)
    selected = np.arange(base.N_NODES)
    paths += [manifest, edge_index, metadata, base.FIGURE6_ROOT / "ico4_node_depth_metadata.csv"]
    if smoke:
        smoke_nodes = base.FIGURE6_ROOT / "smoke_nodes.csv"
        start = int(pd.read_csv(smoke_nodes).node_index.iloc[0])
        selected = np.argsort(task4.geodesic_distances(graph, [start])[0])[:4]
        paths.append(smoke_nodes)
    y = np.array(md.reshape(len(md), base.N_NODES, 21)[rows[:, None], selected], dtype=float)
    # Align support across PCA and depthwise fits.
    y[~(np.isfinite(y) & (y > 0)).all(axis=-1)] = np.nan
    x = np.stack(np.broadcast_arrays(
        np.ones((len(rows), 1)), young.SUBJECT_SEX.eq(2).to_numpy()[:, None],
        thick[rows[:, None], selected],
    ), axis=-1).astype(float)
    basis_path = ROOT / "task3/fig3_basis.npy"
    paths.append(basis_path)
    basis = np.load(basis_path, allow_pickle=False)
    return young.subject_id.to_numpy(str), selected, y, x, graph, basis, paths, nodes


def evaluate(fit, y, x):
    location, scale2, df = task4.predict_depths(fit, x)
    transformed = task4.transform_profiles(y, "log")
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.sqrt(scale2)
        statistic = (transformed - location) / s
        nll = -t.logpdf(statistic, df) + np.log(s) + transformed
        z = base.predictive_z(statistic, df)
    return nll[0], z[0]


def extra_models(implementation):
    if implementation == "corrected":
        return EXTRA
    return ("M01u",) if IMPLEMENTATIONS[implementation]["centered"] else ()


def fit_models(y, x, basis, implementation):
    centered = IMPLEMENTATIONS[implementation]["centered"]
    return (task4.fit_profiles(y, x, "log", centered=centered),
            task4.fit_profiles(y, x, "log", basis, centered=centered))


def pooled_fit(fit, weights, option, implementation, correction=None):
    bandwidth, intercept = option
    if bandwidth == 0:
        return fit
    correction = correction or IMPLEMENTATIONS[implementation]["variance_correction"]
    return task4.pool_with_weights(fit, weights[bandwidth], intercept, correction)


def fit_grid(y, x, basis, weights, grid, prediction_y, prediction_x, implementation="legacy",
             models=None):
    models = models or fit_models(y, x, basis, implementation)
    losses, scores = [], []
    for fit in models:
        loss, z = [], []
        for option in grid:
            pooled = pooled_fit(fit, weights, option, implementation)
            pointwise, scored = evaluate(pooled, prediction_y, prediction_x)
            loss.append(pointwise)
            z.append(scored)
        losses.append(loss)
        scores.append(z)
    return np.array(losses), np.array(scores)


def choose_bandwidth(inner):
    scores = np.mean(inner, axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite inner-fold MLL")
    return np.argmin(scores, axis=1)


def run_fold(outer, y, x, basis, weights, grid, inner_ids, implementation="legacy"):
    n = len(y)
    train = np.arange(n) != outer
    inner_scores = []
    for i in inner_ids:
        keep = train & (np.arange(n) != i)
        loss, _ = fit_grid(y[keep], x[keep], basis, weights, grid, y[i:i+1], x[i:i+1],
                           implementation)
        valid = np.isfinite(loss).all(axis=(0, 1))
        if not valid.any():
            raise RuntimeError(f"No common inner support for held-out participant {i}")
        inner_scores.append(loss[:, :, valid].mean(axis=-1))
    inner_scores = np.array(inner_scores)
    chosen = choose_bandwidth(inner_scores)
    models = fit_models(y[train], x[train], basis, implementation)
    all_loss, all_z = fit_grid(y[train], x[train], basis, weights, grid,
                               y[outer:outer+1], x[outer:outer+1], implementation, models)
    indices = [(0, 0), (0, chosen[0]), (1, 0), (1, chosen[1])]
    extra_loss, extra_z = [], []
    if IMPLEMENTATIONS[implementation]["centered"]:
        unpooled = [j for j, option in enumerate(grid) if not option[1]]
        chosen_u = unpooled[int(choose_bandwidth(inner_scores[:, :1, unpooled])[0])]
        indices.append((0, chosen_u))
        chosen = np.r_[chosen, chosen_u]
    if implementation == "corrected":
        for k in (0, 1):
            fit = pooled_fit(models[k], weights, grid[chosen[k]], implementation, "none")
            pointwise, scored = evaluate(fit, y[outer:outer+1], x[outer:outer+1])
            extra_loss.append(pointwise)
            extra_z.append(scored)
    loss = np.stack([all_loss[a, b] for a, b in indices])
    z = np.stack([all_z[a, b] for a, b in indices])
    if extra_loss:
        loss = np.concatenate([loss, extra_loss])
        z = np.concatenate([z, extra_z])
    common = np.isfinite(loss).all(axis=0) & np.isfinite(z).all(axis=0)
    if not common.any():
        raise RuntimeError("No common outer support")
    curve_valid = np.isfinite(all_loss).all(axis=(0, 1))
    if not curve_valid.any():
        raise RuntimeError("No shared support for descriptive bandwidth curve")
    curve = all_loss[:, :, curve_valid].mean(axis=-1)
    return np.where(common, loss, np.nan), np.where(common, z, np.nan), chosen, curve


def summarize(out, ids, grid, implementation="legacy"):
    models = MODELS + extra_models(implementation)
    from collections import defaultdict

    totals = defaultdict(lambda: np.zeros(8))
    participant, bandwidth, curves = [], [], []
    bands = {"all": range(21), **base.DEPTH_BANDS}
    for i, subject in enumerate(ids):
        with np.load(out / "shards" / f"{i:02d}.npz", allow_pickle=False) as data:
            if data["subject"].item() != subject:
                raise ValueError("Outer fold identity changed")
            loss, z, choice, curve = (data[k] for k in ("loss", "z", "choice", "curve"))
        for j, model in enumerate(models):
            for band, depths in bands.items():
                prediction = loss[j][:, list(depths)]
                participant.append((subject, model, band, np.nanmean(prediction)))
                accumulate(totals, (model, "CN", band, "predictive"), z[j][:, list(depths)])
        for k, model in enumerate(("M01", "M11", "M01u")[:len(choice)]):
            bandwidth.append((subject, model, *grid[choice[k]]))
            if k == 2:
                continue
            curves.extend((subject, model, *option, curve[k, j]) for j, option in enumerate(grid))
    frame = pd.DataFrame(participant, columns=["subject_id", "model", "band", "mll"])
    frame.to_csv(out / "participant_mll.csv", index=False)
    table(totals).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(bandwidth, columns=["subject_id", "model", "bandwidth_mm", "pool_intercept"]).to_csv(
        out / "selected_bandwidths.csv", index=False)
    pd.DataFrame(curves, columns=["subject_id", "model", "bandwidth_mm", "pool_intercept", "mll"]).to_csv(
        out / "nonnested_bandwidth_curve.csv", index=False)
    mll = frame.loc[frame.band.eq("all")].pivot(index="subject_id", columns="model", values="mll")
    mll.mean().rename("mll").to_csv(out / "model_mll.csv")
    draw = np.random.default_rng(196).integers(len(ids), size=(10000, len(ids)))
    deltas = []
    contrasts = [("M01", "M00"), ("M10", "M00"), ("M11", "M00"), ("M11", "M01")]
    if "M01u" in models:
        contrasts += [("M01u", "M00"), ("M01", "M01u")]
    if implementation == "corrected":
        contrasts += [("M01", "M01nc"), ("M11", "M11nc")]
    for left, right in contrasts:
        diff = (mll[left] - mll[right]).to_numpy()
        low, high = np.quantile(diff[draw].mean(axis=1), [.025, .975])
        deltas.append((f"{left}-{right}", diff.mean(), low, high))
    pd.DataFrame(deltas, columns=["contrast", "delta_mll", "ci_low", "ci_high"]).to_csv(
        out / "delta_mll.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--implementation", choices=tuple(IMPLEMENTATIONS), default="corrected",
                        help="corrected: centred intercepts and digamma log-variance correction; "
                             "a1: centred, no variance correction (amendment A1 main); "
                             "legacy: original Task 4 code path")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    corrected = args.implementation == "corrected"
    smoke_dir, full_dir = OUTPUTS[args.implementation]
    if not smoke and full_dir is None:
        parser.error("The legacy full run is frozen in outputs/task4_log")
    out = ROOT / (smoke_dir if smoke else full_dir)
    ids, nodes, y, x, graph, basis, paths, _ = inputs(smoke)
    grid = GRID if not smoke else [GRID[0], (8., False), (8., True)]
    (out / "shards").mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        if not smoke and (args.fold is None or not 0 <= args.fold < len(ids)):
            parser.error("Full fitting requires --fold 0 through 36")
        outer = 0 if smoke else args.fold
        inner = np.flatnonzero(np.arange(len(ids)) != outer)
        weights = {b: task4.kernel_weights(graph, b, nodes)[:, nodes]
                   for b in sorted({b for b, _ in grid if b > 0})}
        arrays = run_fold(outer, y, x, basis, weights, grid, inner[:2] if smoke else inner,
                          args.implementation)
        temporary = out / "shards" / f"{outer:02d}.tmp.npz"
        np.savez_compressed(temporary, loss=arrays[0], z=arrays[1], choice=arrays[2],
                            curve=arrays[3], subject=ids[outer])
        temporary.replace(out / "shards" / f"{outer:02d}.npz")
        if not smoke:
            return
    summarize(out, ids[:1] if smoke else ids, grid, args.implementation)
    (out / "README.md").write_text(
        "# Task 4 log-scale nested LOO\n\n"
        + ("Corrected implementation: covariates centred per node, pooled intercept = kernel mean of "
           "local means, unpooled intercept = local mean, log-variance digamma correction. Grid and "
           "rules unchanged from the original run in task4_log. M01u: nested choice restricted to "
           "unpooled-intercept options (R6 sensitivity). M01nc/M11nc: chosen bandwidth without the "
           "variance correction.\n\n" if corrected else
           "Amendment A1 implementation: centred per node, no log-variance correction. M01u (main "
           "model) is the nested choice restricted to unpooled-intercept options.\n\n"
           if args.implementation == "a1" else "Legacy implementation.\n\n") +
        "The four Figure 3 basis vectors were fixed before fitting. Bandwidth and intercept smoothing "
        "are selected independently for M01 and M11 by inner LOO with matched support. "
        "The bandwidth curve is descriptive and nonnested.\n", encoding="utf-8")
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in dict.fromkeys(paths)],
        "parameters": {"mode": args.mode, "scale": "log", "grid": grid,
                       "implementation": args.implementation, **IMPLEMENTATIONS[args.implementation],
                       "seed": 196, "bootstrap_n": 10000, "nodes": len(nodes)},
        "environment": task4.platform.python_version(),
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
