"""Descriptive pooled and unpooled slope maps for the log-scale young reference."""
import argparse
import json
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel
import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.task4_nested import ROOT, inputs
from analysis_results.figure6_new import run_young_reference as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    _, selected, y, x, graph, _, paths, nodes = inputs(smoke)
    selected_bandwidths = ROOT / "task4_log/selected_bandwidths.csv"
    if smoke:
        bandwidth, intercept = 8., True
    else:
        paths.append(selected_bandwidths)
        counts = pd.read_csv(selected_bandwidths).query("model == 'M01'").groupby(
            ["bandwidth_mm", "pool_intercept"]).size()
        bandwidth, intercept = counts.idxmax()
    fit = task4.fit_profiles(y, x, "log")
    weights = task4.kernel_weights(graph, bandwidth, selected)[:, selected]
    pooled = fit if bandwidth == 0 else task4.pool_with_weights(fit, weights, intercept)
    manifest = json.loads((ROOT / "task0/run_metadata.json").read_text())["inputs"]
    coordinates = {hemi: nibabel.freesurfer.read_geometry(
        Path(manifest[f"{hemi} white surface"]["path"]))[0] for hemi in ("lh", "rh")}
    selected_metadata = nodes.iloc[selected].reset_index(drop=True)
    out = ROOT / ("task4_maps_smoke" if smoke else "task4_maps")
    out.mkdir(parents=True, exist_ok=True)
    curves = ROOT / ("task4_nested_smoke" if smoke else "task4_log") / "nonnested_bandwidth_curve.csv"
    paths.append(curves)
    curve = pd.read_csv(curves).groupby(["model", "pool_intercept", "bandwidth_mm"]).mll.mean()
    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for (model, pooled_intercept), line in curve.groupby(level=["model", "pool_intercept"]):
        values = line.droplevel(["model", "pool_intercept"])
        label = f"{model}, intercept {'pooled' if pooled_intercept else 'unpooled'}"
        axis.plot(values.index, values, marker="o", label=label)
    axis.set(xlabel="Bandwidth (mm)", ylabel="Mean negative log predictive density",
             title="Nonnested descriptive bandwidth curve")
    axis.legend()
    fig.savefig(out / "nonnested_bandwidth_curve.png", dpi=160)
    plt.close(fig)
    for p, predictor in enumerate(("sex", "thickness"), start=1):
        fig, axes = plt.subplots(3, 4, figsize=(12, 8), constrained_layout=True)
        csv = []
        for i, (band, depths) in enumerate(base.DEPTH_BANDS.items()):
            slopes = [np.mean(model.beta[:, depths, p], axis=1) for model in (fit, pooled)]
            finite = np.abs(np.concatenate(slopes))
            limit = max(np.nanquantile(finite, .98), np.finfo(float).eps)
            for j, (model, slope) in enumerate(zip(("Unpooled", "Pooled"), slopes, strict=True)):
                csv.extend(zip(selected, [band] * len(selected), [model] * len(selected), slope, strict=True))
                for k, (hemi, vertices) in enumerate(coordinates.items()):
                    ax = axes[i, j * 2 + k]
                    ax.scatter(vertices[:, 1], vertices[:, 2], color="0.88", s=2)
                    mask = selected_metadata.hemisphere.eq(hemi)
                    coords = vertices[selected_metadata.loc[mask, "ico_node_id"].to_numpy(int)]
                    plotted = ax.scatter(coords[:, 1], coords[:, 2], c=slope[mask], cmap="coolwarm",
                                         vmin=-limit, vmax=limit, s=6)
                    ax.set(title=f"{band} | {model} | {hemi}", aspect="equal")
                    ax.axis("off")
            fig.colorbar(plotted, ax=axes[i], label=f"{predictor} slope")
        fig.savefig(out / f"{predictor}_slopes.png", dpi=160)
        plt.close(fig)
        pd.DataFrame(csv, columns=["node_index", "band", "model", "slope"]).to_csv(
            out / f"{predictor}_slopes.csv", index=False)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in dict.fromkeys(paths)],
        "parameters": {"mode": args.mode, "nodes": len(selected), "scale": "log",
                       "bandwidth": float(bandwidth), "pool_intercept": bool(intercept),
                       "purpose": "descriptive all-training fit at modal nested bandwidth"},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "nibabel", "matplotlib")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
