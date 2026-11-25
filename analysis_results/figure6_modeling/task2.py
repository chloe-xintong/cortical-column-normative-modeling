"""Young-reference four-family LOO, with Slurm shards and paired inference."""
import argparse
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from analysis_results.figure6_modeling.task1 import accumulate, table
from analysis_results.figure6_new import run_young_reference as base, warped_delta

MODELS = ("A", "B", "C", "D")
CONTRASTS = ("B-A", "D-A", "D-B", "A-C")
CHUNK = 8


def gaussian(y, x, target, x_target, log=False):
    if log:
        if np.any(y <= 0) or target <= 0:
            return np.nan, np.nan
        y, response = np.log(y), np.log(target)
    else:
        response = target
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    df = len(y) - x.shape[1]
    if rank != x.shape[1] or df <= 0:
        return np.nan, np.nan
    leverage = np.square(x_target @ np.linalg.pinv(x)).sum()
    scale = np.linalg.norm(y - x @ beta) / np.sqrt(df) * np.sqrt(1 + leverage)
    if not np.isfinite(scale) or scale <= 0:
        return np.nan, np.nan
    statistic = (response - x_target @ beta) / scale
    nll = -t.logpdf(statistic, df) + np.log(scale) + (response if log else 0)
    return base.predictive_z(statistic, df), nll


def fit_nodes(nodes, young, md, thickness):
    from analysis_results.figure6_new.compare_loo_models import fit_warped_z

    z = np.full((len(young), len(nodes), base.N_DEPTHS, 4), np.nan)
    nll = z.copy()
    rows = young.matrix_row_index.to_numpy(int)
    sex = young.SUBJECT_SEX.eq(2).to_numpy(float)
    simple = np.column_stack((np.ones(len(rows)), sex))
    failures = 0
    for j, node in enumerate(nodes):
        x = np.column_stack((simple, thickness[rows, node]))
        for d in range(base.N_DEPTHS):
            y = md[rows, node * base.N_DEPTHS + d].astype(float)
            eligible = np.isfinite(y) & np.isfinite(x).all(axis=1)
            if eligible.sum() < 11:
                continue
            for i in np.flatnonzero(eligible):
                train = eligible.copy()
                train[i] = False
                xx, yy = x[train], y[train]
                for k, design, log in ((0, x, False), (2, simple, False), (3, x, True)):
                    z[i, j, d, k], nll[i, j, d, k] = gaussian(
                        yy, design[train], y[i], design[i], log
                    )
                if not np.isfinite(nll[i, j, d, 0]):
                    continue
                try:
                    z[i, j, d, 1], nll[i, j, d, 1] = fit_warped_z(
                        yy, xx[:, 1], xx[:, 2], y[i], x[i, 1], x[i, 2],
                        "figure6_task2", return_nll=True,
                    )
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                    failures += 1
    return z, nll, failures


def summarize(parts, ids, out):
    from collections import defaultdict

    totals = defaultdict(lambda: np.zeros(8))
    nll_sum = np.zeros((len(ids), 4))
    counts = np.zeros(len(ids), dtype=int)
    failures = 0
    for part in parts:
        with np.load(part, allow_pickle=False) as data:
            if not np.array_equal(data["ids"], ids):
                raise ValueError(f"Participant order mismatch in {part}")
            z, nll = data["z"], data["nll"]
            failures += int(data["failures"])
        common = np.isfinite(nll).all(axis=-1) & np.isfinite(z).all(axis=-1)
        counts += common.sum(axis=(1, 2))
        nll_sum += np.where(common[..., None], nll, 0).sum(axis=(1, 2))
        for k, model in enumerate(MODELS):
            values = np.where(common, z[..., k], np.nan)
            for band, depths in {"all": range(21), **base.DEPTH_BANDS}.items():
                accumulate(totals, (model, "CN", band, "predictive"), values[:, :, list(depths)])
    if not counts.all():
        raise ValueError("A participant has no jointly valid predictions")
    participant = pd.DataFrame(nll_sum / counts[:, None], columns=MODELS)
    participant.insert(0, "subject_id", ids)
    participant["n_common"] = counts
    participant.to_csv(out / "participant_mll.csv", index=False)
    participant[list(MODELS)].mean().rename("mll").to_csv(out / "model_mll.csv")
    calibration = table(totals)
    calibration.to_csv(out / "calibration.csv", index=False)
    sample = np.random.default_rng(196).integers(len(ids), size=(10000, len(ids)))
    intervals = []
    for contrast in CONTRASTS:
        a, b = contrast.split("-")
        diff = (participant[a] - participant[b]).to_numpy()
        low, high = np.quantile(diff[sample].mean(axis=1), [0.025, 0.975])
        intervals.append((contrast, diff.mean(), low, high))
    pd.DataFrame(intervals, columns=["contrast", "delta_mll", "ci_low", "ci_high"]).to_csv(
        out / "delta_mll.csv", index=False
    )
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    started = time.time()
    young, _, _, md, thickness, _, _ = warped_delta.inputs()
    ids = young.subject_id.to_numpy(str)
    out = base.REPO / "analysis_results/figure6_modeling/outputs" / (
        "task2" if args.mode == "full" else "task2_smoke"
    )
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    smoke_nodes = base.FIGURE6_ROOT / "smoke_nodes.csv"
    n_shards = (base.N_NODES + CHUNK - 1) // CHUNK
    if args.mode == "smoke":
        nodes = pd.read_csv(smoke_nodes).node_index.unique()[:4]
        index = 0
        n_shards = 1
    elif args.summarize:
        nodes = []
    elif args.shard is None or not 0 <= args.shard < n_shards:
        parser.error(f"full fitting requires --shard from 0 to {n_shards - 1}")
    else:
        index = args.shard
        nodes = range(index * CHUNK, min((index + 1) * CHUNK, base.N_NODES))
    if not args.summarize:
        z, nll, failures = fit_nodes(nodes, young, md, thickness)
        temporary = shards / f"{index:04d}.tmp.npz"
        np.savez_compressed(temporary, z=z, nll=nll, ids=ids, failures=failures)
        temporary.replace(shards / f"{index:04d}.npz")
    if args.mode == "full" and not args.summarize:
        return
    failures = summarize([shards / f"{i:04d}.npz" for i in range(n_shards)], ids, out)
    feature = base.FEATURE_ROOT
    fig7 = base.FIGURE7_ROOT / "inputs"
    paths = [feature / "matrices/X_ico4_md.npy", feature / "subject_order.csv",
             base.FIGURE6_ROOT / "inputs/X_ico4_local_freesurfer_thickness.npy",
             base.FIGURE6_ROOT / "ico4_node_metadata.csv",
             base.FIGURE6_ROOT / "ico4_node_depth_metadata.csv",
             *(fig7 / name for name in ("cohort_flow_coverage95_n313.csv",
                "final_analysis_roster.csv", "X_figure7_ico4_md.npy",
                "X_figure7_local_freesurfer_thickness.npy"))]
    if args.mode == "smoke":
        paths.append(smoke_nodes)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in paths],
        "parameters": {"mode": args.mode, "bootstrap_n": 10000, "seed": 196,
                       "shards": n_shards, "warped_fit_failures": failures,
                       "comparison_support": "jointly finite predictions for A, B, C, D"},
        "environment": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scipy", "pcntoolkit")
        }},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
