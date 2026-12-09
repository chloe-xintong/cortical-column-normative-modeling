"""Compare leverage corrections and quantify second-stage tail disagreement."""
import argparse
import json
import subprocess
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.delta_consistency import correlation, evaluate_node
from analysis_results.figure6_new import run_young_reference as base, warped_delta

BOUNDARIES = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, np.inf])


def paired_correlations(delta, residual, leverage):
    common = np.isfinite(delta) & np.isfinite(residual) & np.isfinite(leverage) & (leverage > -1)
    d, e, h = delta[common], residual[common], leverage[common]
    raw = correlation(d, e)
    adjusted = correlation(d, e / (1 + h))
    return raw, adjusted, adjusted - raw, len(d)


def disagreement(t_z, delta_z):
    paired = np.isfinite(t_z) & np.isfinite(delta_z)
    t, d = t_z[paired], delta_z[paired]
    absolute_t = np.abs(t)
    difference = d - t
    aligned = difference * np.sign(t)
    bin_id = np.searchsorted(BOUNDARIES, absolute_t, side="right") - 1
    return bin_id, difference, aligned, (absolute_t > 2) != (np.abs(d) > 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--scale", choices=("raw", "log"), default="raw")
    args = parser.parse_args()
    started = time.time()
    folder = base.REPO / "analysis_results/figure6_modeling/outputs"
    metadata_path = folder / "task6_delta/run_metadata.json"
    bundle = base.REPO / "analysis_results/figure6_new/outputs/warped_delta_382DBdHx"
    data = warped_delta.inputs()
    targets = data[1]
    roster = pd.read_csv(bundle / "participants.csv")
    if not roster.subject_id.equals(targets.subject_id):
        raise ValueError("Frozen delta roster does not match target order")
    delta = np.load(bundle / "delta_md.npy", mmap_mode="r")
    thickness = np.load(bundle / "target_thickness.npy", mmap_mode="r")
    cn = targets.diagnosis_at_scan.eq("Normal").to_numpy()
    age = targets.actual_age.to_numpy(float)
    sex = targets.SUBJECT_SEX.eq(2).to_numpy(float)
    smoke = base.FIGURE6_ROOT / "smoke_nodes.csv"
    nodes = pd.read_csv(smoke).node_index.unique()[:4] if args.mode == "smoke" else range(base.N_NODES)
    positions = []
    buckets = {band: [] for band in ("all", *base.DEPTH_BANDS)}
    for node in nodes:
        observed = delta[:, node]
        residual, h, predictive_t, t_z, delta_z = evaluate_node(
            node, data, observed, thickness[:, node], age, sex, cn, args.scale
        )
        for band, depths in base.DEPTH_BANDS.items():
            for d in depths:
                positions.append((
                    node, d, band, *paired_correlations(observed[:, d], residual[:, d], h[:, d]),
                    correlation(observed[:, d], predictive_t[:, d]), correlation(t_z[:, d], delta_z[:, d]),
                ))
            items = disagreement(t_z[:, depths], delta_z[:, depths])
            buckets[band].append(items)
            buckets["all"].append(items)
    out = folder / ("delta_tail_diagnostic" if args.mode == "full" else "delta_tail_smoke")
    if args.scale == "log":
        out = out.with_name(out.name + "_log")
    out.mkdir(parents=True, exist_ok=True)
    position = pd.DataFrame(positions, columns=[
        "node", "depth", "band", "r_residual", "r_leverage_adjusted", "r_change", "n",
        "delta_predictive_t_r", "stage2_z_r",
    ])
    position.to_csv(out / "position_correlation.csv", index=False)
    summary = []
    for band, part in [("all", position), *position.groupby("band")]:
        values = part.r_change.dropna()
        low, median, high = values.quantile([0.025, 0.5, 0.975])
        summary.append((band, len(values), part.r_residual.median(), part.r_leverage_adjusted.median(),
                        low, median, high, values.gt(0).mean()))
    pd.DataFrame(summary, columns=[
        "band", "positions", "median_r_raw", "median_r_adjusted", "change_q025",
        "change_median", "change_q975", "fraction_improved",
    ]).to_csv(out / "correlation_change_distribution.csv", index=False)
    rows = []
    for band, chunks in buckets.items():
        bin_id, difference, aligned, discordant = map(np.concatenate, zip(*chunks))
        for i, (lo, hi) in enumerate(zip(BOUNDARIES[:-1], BOUNDARIES[1:])):
            mask = bin_id == i
            if not mask.any():
                continue
            abs_diff = np.abs(difference[mask])
            rows.append((band, lo, hi, int(mask.sum()), difference[mask].mean(),
                         aligned[mask].mean(), np.median(abs_diff), np.quantile(abs_diff, .95),
                         np.mean(abs_diff > .5), discordant[mask].mean()))
    pd.DataFrame(rows, columns=[
        "band", "abs_t_lower_inclusive", "abs_t_upper_exclusive", "n", "mean_delta_minus_t",
        "mean_direction_aligned_difference", "median_abs_difference", "p95_abs_difference",
        "fraction_abs_difference_gt_0_5", "extreme_class_disagreement",
    ]).to_csv(out / "stage2_tail_disagreement.csv", index=False)
    comparison_paths = []
    if args.scale == "log" and args.mode == "full":
        comparison_paths = [folder / "task6_delta/position_consistency.csv",
                            folder / "delta_tail_diagnostic/stage2_tail_disagreement.csv"]
        original = pd.read_csv(comparison_paths[0]).rename(columns={
            "node_index": "node", "depth_index": "depth", "delta_residual_r": "r_residual",
        })
        keys = ["node", "depth", "band"]
        correlations = ["r_residual", "delta_predictive_t_r", "stage2_z_r"]
        matched = original[keys + correlations].merge(position[keys + correlations],
                                                       on=keys, suffixes=("_raw", "_log"),
                                                       validate="one_to_one")
        matched.to_csv(out / "position_scale_comparison.csv", index=False)
        metrics = [f"{metric}_{scale}" for metric in correlations for scale in ("raw", "log")]
        pd.concat([matched.assign(band="all"), matched]).groupby("band")[metrics].quantile(
            [0.025, 0.5, 0.975]).to_csv(out / "position_scale_distribution.csv")
        bins = ["band", "abs_t_lower_inclusive", "abs_t_upper_exclusive"]
        current = pd.read_csv(out / "stage2_tail_disagreement.csv")
        pd.read_csv(comparison_paths[1]).merge(current, on=bins, suffixes=("_raw", "_log"),
                                                validate="one_to_one").to_csv(
            out / "stage2_tail_scale_comparison.csv", index=False)
    inputs = json.loads(metadata_path.read_text())["inputs"]
    inputs.extend({"path": str(path), "sha256": base.sha256(path)} for path in comparison_paths)
    if args.mode == "smoke":
        inputs.append({"path": str(smoke), "sha256": base.sha256(smoke)})
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": inputs,
        "parameters": {"mode": args.mode, "scale": args.scale, "nodes": len(nodes),
                       "absolute_t_bin_edges": BOUNDARIES[:-1].tolist()},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "nibabel")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
