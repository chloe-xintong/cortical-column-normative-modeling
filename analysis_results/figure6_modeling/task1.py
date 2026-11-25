"""Compare legacy and predictive calibration on frozen Figure 6 inputs."""
import argparse
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from analysis_results.figure6_new import run_young_reference as base, warped_delta


def accumulate(totals, key, values):
    z = values[np.isfinite(values)]
    totals[key] += [len(z), z.sum(), z @ z, *(np.sum(np.abs(z) <= k) for k in (1, 2, 3)),
                    np.sum(z > 2), np.sum(z < -2)]


def table(totals):
    rows = []
    for key, (n, total, squares, *counts) in sorted(totals.items()):
        mean = total / n if n else np.nan
        sd = np.sqrt(max(0, (squares - total * mean) / (n - 1))) if n > 1 else np.nan
        rows.append((*key, int(n), mean, sd, *(value / n if n else np.nan for value in counts)))
    return pd.DataFrame(rows, columns=[
        "model", "group", "band", "z_method", "n", "mean", "sd",
        "coverage_1", "coverage_2", "coverage_3", "upper_tail_2", "lower_tail_2",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--delta-root", type=Path, default=(
        base.REPO / "analysis_results/figure6_new/outputs/warped_delta_382DBdHx"
    ))
    args = parser.parse_args()
    started = time.time()
    young, targets, _, md, thick, _, _ = warped_delta.inputs()
    paths = [args.delta_root / name for name in (
        "delta_md.npy", "target_thickness.npy", "participants.csv", "merge_report.json",
    )]
    delta = np.load(paths[0], mmap_mode="r")
    thickness = np.load(paths[1], mmap_mode="r")
    subjects = pd.read_csv(paths[2])
    if not subjects.subject_id.equals(targets.subject_id) or delta.shape != (
        len(targets), base.N_NODES, base.N_DEPTHS
    ) or thickness.shape != delta.shape[:2]:
        raise ValueError("Frozen delta arrays or roster do not match the task 0 cohort")
    sex = young.SUBJECT_SEX.eq(2).to_numpy(float)
    rows = young.matrix_row_index.to_numpy(int)
    dx = subjects.diagnosis_at_scan.to_numpy()
    cn = dx == "Normal"
    design = np.column_stack([np.ones(len(dx)), (subjects.actual_age - 60) / 10,
                              subjects.SUBJECT_SEX.eq(2)])
    smoke = base.FIGURE6_ROOT / "smoke_nodes.csv"
    nodes = pd.read_csv(smoke).node_index.unique()[:4] if args.mode == "smoke" else range(base.N_NODES)
    by_depth = {d: band for band, depths in base.DEPTH_BANDS.items() for d in depths}
    totals = defaultdict(lambda: np.zeros(8))
    for node in nodes:
        adjusted = np.column_stack([design, thickness[:, node]])
        for depth in range(base.N_DEPTHS):
            bands = ("all", by_depth[depth])
            y = md[rows, node * base.N_DEPTHS + depth].astype(float)
            for method in ("legacy", "predictive"):
                fit = base.fit_position(y, sex, thick[rows, node], 10, method)
                if fit is not None:
                    for band in bands:
                        accumulate(totals, ("young_reference", "CN", band, method), fit["loo_z"])
                for model, x in (("age_sex", design), ("age_sex_thickness", adjusted)):
                    _, z = warped_delta.score(delta[:, node, depth], x, cn, method)
                    for group in ("Normal", "MCI", "AD"):
                        for band in bands:
                            accumulate(totals, (model, group, band, method), z[dx == group])
    out = base.REPO / "analysis_results/figure6_modeling/outputs" / (
        "task1" if args.mode == "full" else "task1_smoke"
    )
    out.mkdir(parents=True, exist_ok=True)
    summary = table(totals)
    young_mask = summary.model.eq("young_reference")
    index = ["model", "group", "band"]
    for name, part in (("young_reference", summary[young_mask]), ("stage2", summary[~young_mask])):
        part.set_index(index + ["z_method"]).unstack("z_method").to_csv(out / f"{name}_calibration.csv")
    paths += [
        base.FEATURE_ROOT / "matrices/X_ico4_md.npy", base.FEATURE_ROOT / "subject_order.csv",
        base.FIGURE6_ROOT / "inputs/X_ico4_local_freesurfer_thickness.npy",
        base.FIGURE6_ROOT / "ico4_node_metadata.csv", base.FIGURE6_ROOT / "ico4_node_depth_metadata.csv",
        *(base.FIGURE7_ROOT / "inputs" / name for name in (
            "cohort_flow_coverage95_n313.csv", "final_analysis_roster.csv",
            "X_figure7_ico4_md.npy", "X_figure7_local_freesurfer_thickness.npy",
        )),
    ]
    if args.mode == "smoke":
        paths.append(smoke)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "inputs": [{"path": str(path), "sha256": base.sha256(path)} for path in paths],
        "parameters": {"mode": args.mode, "nodes": len(nodes), "methods": ["legacy", "predictive"]},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
