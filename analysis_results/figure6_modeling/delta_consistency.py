"""Compare frozen warped perturbations with young-reference predictive T."""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nibabel.freesurfer.io import read_geometry
from scipy.stats import pearsonr

from analysis_results.figure6_new import run_young_reference as base, warped_delta


def correlation(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(pearsonr(a, b).statistic)


def icc_agreement(a, b):
    """Two-way absolute agreement, single measurement ICC(A,1)."""
    scores = np.column_stack([a, b])
    n, k = scores.shape
    if n < 2:
        return np.nan
    grand = scores.mean()
    subject = scores.mean(axis=1)
    method = scores.mean(axis=0)
    ms_subject = k * np.var(subject, ddof=1)
    ms_method = n * np.var(method, ddof=1)
    ms_error = np.square(scores - subject[:, None] - method + grand).sum() / ((n - 1) * (k - 1))
    denominator = ms_subject + (k - 1) * ms_error + k * (ms_method - ms_error) / n
    return (ms_subject - ms_error) / denominator if denominator > 0 else np.nan


def evaluate_node(node, data, delta, stage_thickness, age, sex, cn, scale="raw"):
    young, targets, _, md, thickness, md7, thickness7 = data
    rows = young.matrix_row_index.to_numpy(int)
    y_sex = young.SUBJECT_SEX.eq(2).to_numpy(float)
    yt = thickness[rows, node]
    ot = base.extract_target_node(thickness, thickness7, targets, node, True)
    if not np.allclose(ot, stage_thickness, equal_nan=True):
        raise ValueError(f"Delta thickness disagrees at node {node}")
    target_y = base.extract_target_node(md, md7, targets, node, False)
    reference_y = md[rows, node * base.N_DEPTHS:(node + 1) * base.N_DEPTHS]
    if scale == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            reference_y = np.log(np.where(reference_y > 0, reference_y, np.nan).astype(float))
            target_y = np.log(np.where(target_y > 0, target_y, np.nan).astype(float))
    elif scale != "raw":
        raise ValueError(f"Unsupported scale: {scale}")
    design = np.column_stack((np.ones(len(sex)), sex, ot))
    stage = np.column_stack((np.ones(len(sex)), (age - 60) / 10, sex, ot))
    residual = np.full_like(delta, np.nan, dtype=float)
    leverage = residual.copy()
    t_z = residual.copy()
    z_t = residual.copy()
    z_delta = residual.copy()
    for depth, y in enumerate(reference_y.T):
        fit = base.fit_position(y.astype(float), y_sex, yt, 10)
        if fit is None:
            continue
        r = target_y[:, depth] - design @ fit["beta"]
        h = np.einsum("ij,jk,ik->i", design, fit["xtx_inverse"], design)
        t = base.predictive_z(
            r / (fit["residual_sd"] * np.sqrt(1 + h)), fit["n_train"] - fit["rank"]
        )
        residual[:, depth], leverage[:, depth], t_z[:, depth] = r, h, t
        _, z_t[:, depth] = warped_delta.score(t, stage, cn)
        _, z_delta[:, depth] = warped_delta.score(delta[:, depth], stage, cn)
    return residual, leverage, t_z, z_t, z_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--delta-root", type=Path, default=(
        base.REPO / "analysis_results/figure6_new/outputs/warped_delta_382DBdHx"
    ))
    args = parser.parse_args()
    start = time.time()
    data = warped_delta.inputs()
    targets, depths = data[1:3]
    dpaths = [args.delta_root / name for name in (
        "delta_md.npy", "target_thickness.npy", "participants.csv", "merge_report.json",
    )]
    delta, thickness = (np.load(path, mmap_mode="r") for path in dpaths[:2])
    roster = pd.read_csv(dpaths[2])
    if not roster.subject_id.equals(targets.subject_id) or delta.shape != (
        len(targets), base.N_NODES, base.N_DEPTHS
    ) or thickness.shape != delta.shape[:2] or json.loads(dpaths[3].read_text())["status"] != "complete":
        raise ValueError("Frozen delta bundle does not match the validated cohort")
    cn = targets.diagnosis_at_scan.eq("Normal").to_numpy()
    age = targets.actual_age.to_numpy(float)
    sex = targets.SUBJECT_SEX.eq(2).to_numpy(float)
    smoke = base.FIGURE6_ROOT / "smoke_nodes.csv"
    nodes = pd.read_csv(smoke).node_index.unique()[:4] if args.mode == "smoke" else range(base.N_NODES)
    node_meta = base.FIGURE6_ROOT / "ico4_node_metadata.csv"
    meta = pd.read_csv(node_meta).set_index("node_index")
    surfaces = {h: Path(f"/home/apps/freesurfer/subjects/fsaverage4/surf/{h}.white") for h in ("lh", "rh")}
    coords = {h: read_geometry(str(path))[0] for h, path in surfaces.items()}
    positions = []
    valid_count = np.zeros(len(cn), dtype=int)
    extreme_t = valid_count.copy()
    extreme_delta = valid_count.copy()
    ratios = []
    bands = {d: band for band, ds in base.DEPTH_BANDS.items() for d in ds}
    for node in nodes:
        values = delta[:, node, :]
        thick = thickness[:, node]
        r, h, t, zt, zd = evaluate_node(node, data, values, thick, age, sex, cn)
        valid = np.isfinite(zt) & np.isfinite(zd)
        valid_count += valid.sum(axis=1)
        extreme_t += (valid & (np.abs(zt) > 2)).sum(axis=1)
        extreme_delta += (valid & (np.abs(zd) > 2)).sum(axis=1)
        hemi, vertex = meta.loc[node, ["hemisphere", "ico_node_id"]]
        x, y, z = coords[hemi][int(vertex)]
        for d in range(base.N_DEPTHS):
            keep = np.isfinite(values[:, d]) & np.isfinite(r[:, d]) & (np.abs(r[:, d]) > 1e-12)
            ratio = values[keep, d] / r[keep, d]
            rr = correlation(r[:, d], values[:, d])
            positions.append((node, d, bands[d], hemi, x, y, z, rr,
                              correlation(t[:, d], values[:, d]), correlation(zt[:, d], zd[:, d]),
                              correlation(ratio, thick[keep]), correlation(ratio, h[keep, d]),
                              int(keep.sum()), int(valid[:, d].sum())))
            groups = np.flatnonzero(keep)
            if len(groups):
                ratios.extend((node, d, thick[i], h[i, d], value) for i, value in zip(groups, ratio)
                              if (node * 21 + d + i) % (1 if args.mode == "smoke" else 157) == 0)
    out = base.REPO / "analysis_results/figure6_modeling/outputs" / (
        "task6_delta" if args.mode == "full" else "task6_delta_smoke"
    )
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(positions, columns=[
        "node_index", "depth_index", "band", "hemisphere", "x", "y", "z",
        "delta_residual_r", "delta_predictive_t_r", "stage2_z_r",
        "ratio_thickness_r", "ratio_leverage_r", "ratio_n", "paired_stage2_n",
    ])
    frame.to_csv(out / "position_consistency.csv", index=False)
    metrics = ["delta_residual_r", "delta_predictive_t_r", "stage2_z_r", "ratio_thickness_r", "ratio_leverage_r"]
    summaries = pd.concat([frame.assign(band="all"), frame]).groupby("band")[metrics].quantile([0.025, 0.5, 0.975])
    summaries.to_csv(out / "position_distribution.csv")
    burden = targets[["subject_id", "diagnosis_at_scan"]].copy()
    denom = np.where(valid_count > 0, valid_count, np.nan)
    burden["paired_positions"] = valid_count
    burden["t_burden"] = extreme_t / denom
    burden["delta_burden"] = extreme_delta / denom
    burden["mean"] = (burden.t_burden + burden.delta_burden) / 2
    burden["difference"] = burden.delta_burden - burden.t_burden
    burden.to_csv(out / "participant_burden.csv", index=False)
    comparison = burden.dropna(subset=["difference"])
    reports = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, subset in [("all", comparison), *comparison.groupby("diagnosis_at_scan")]:
        diff = subset.difference
        bias, sd = diff.mean(), diff.std()
        reports.append((name, len(subset), bias, bias - 1.96 * sd, bias + 1.96 * sd,
                        icc_agreement(subset.t_burden, subset.delta_burden)))
        if name == "all":
            for value, style in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
                ax.axhline(value, linestyle=style, color="0.4")
        else:
            ax.scatter(subset["mean"], diff, s=12, label=name, alpha=0.65)
    ax.set(xlabel="Mean burden", ylabel="Delta burden minus T burden")
    ax.legend()
    fig.savefig(out / "bland_altman.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(reports, columns=["group", "n", "bias", "loa_low", "loa_high", "icc_a1"]).to_csv(
        out / "burden_agreement.csv", index=False
    )
    node_corr = frame.groupby(["band", "hemisphere", "node_index", "y", "z"], as_index=False).delta_residual_r.mean()
    fig, axes = plt.subplots(3, 2, figsize=(8, 9), constrained_layout=True)
    for i, band in enumerate(base.DEPTH_BANDS):
        for j, hemi in enumerate(surfaces):
            ax = axes[i, j]
            vertex = coords[hemi]
            ax.scatter(vertex[:, 1], vertex[:, 2], s=2, c="0.87")
            chunk = node_corr.loc[node_corr.band.eq(band) & node_corr.hemisphere.eq(hemi)]
            plotted = ax.scatter(chunk.y, chunk.z, c=chunk.delta_residual_r, s=8,
                                 vmin=-1, vmax=1, cmap="coolwarm")
            ax.set(title=f"{band} | {hemi}", aspect="equal")
            ax.axis("off")
    fig.colorbar(plotted, ax=axes, label="Mean position Pearson r")
    fig.savefig(out / "delta_residual_maps.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for metric, ax in zip(("delta_residual_r", "stage2_z_r"), axes):
        ax.hist(frame[metric].dropna(), bins=np.linspace(-1, 1, 41))
        ax.set(xlabel="Pearson r", ylabel="Positions", title=metric)
    fig.savefig(out / "correlation_distributions.png", dpi=170)
    plt.close(fig)
    ratio_table = pd.DataFrame(ratios, columns=["node_index", "depth_index", "thickness", "leverage", "ratio"])
    ratio_table.to_csv(out / "ratio_plot_sample.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    limits = ratio_table.ratio.quantile([0.01, 0.99]).to_numpy()
    for key, ax in zip(("thickness", "leverage"), axes):
        subset = ratio_table.loc[ratio_table.ratio.between(*limits)]
        ax.hexbin(subset[key], subset.ratio, gridsize=38, mincnt=1, bins="log")
        ax.set(xlabel=key, ylabel="Delta MD / raw residual", title="Central 98% of sampled ratios")
    fig.savefig(out / "ratio_relationships.png", dpi=170)
    plt.close(fig)
    input_paths = [*dpaths, *surfaces.values(), node_meta, base.FIGURE6_ROOT / "ico4_node_depth_metadata.csv",
                   base.FEATURE_ROOT / "subject_order.csv", base.FEATURE_ROOT / "matrices/X_ico4_md.npy",
                   base.FIGURE6_ROOT / "inputs/X_ico4_local_freesurfer_thickness.npy",
                   *(base.FIGURE7_ROOT / "inputs" / name for name in (
                       "cohort_flow_coverage95_n313.csv", "final_analysis_roster.csv",
                       "X_figure7_ico4_md.npy", "X_figure7_local_freesurfer_thickness.npy",
                   ))]
    if args.mode == "smoke":
        input_paths.append(smoke)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": [{"path": str(path), "sha256": base.sha256(path)} for path in input_paths],
        "parameters": {"mode": args.mode, "nodes": len(nodes), "ratio_residual_floor": 1e-12,
                       "burden_threshold": 2, "icc": "two-way absolute agreement, single measurement"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "started_utc_epoch": start, "elapsed_seconds": time.time() - start,
    })


if __name__ == "__main__":
    main()
