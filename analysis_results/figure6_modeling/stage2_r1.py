"""Descriptive older-CN MD calibration on the R1-selected family."""
import argparse
import json
import subprocess
import time
from collections import defaultdict
from importlib.metadata import version

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.task1 import accumulate, table
from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
CHUNK = 8
N_SHARDS = (base.N_NODES + CHUNK - 1) // CHUNK


def select_family(intervals, calibration):
    upper = intervals.set_index("contrast").loc["D-B", "ci_high"]
    d = calibration.loc[calibration.model.eq("D") & calibration.band.eq("all")].iloc[0]
    return "D" if upper < 0.01 and all(
        0.015 <= v <= 0.035 for v in (d.upper_tail_2, d.lower_tail_2)
    ) else "B"


def calibrate(nodes, family):
    _, targets, _, md, thickness, _, _ = warped_delta.inputs()
    cn = targets.loc[targets.diagnosis_at_scan.eq("Normal")]
    rows = cn.matrix_row_index.to_numpy(int)
    age = cn.actual_age.to_numpy(float)
    sex = cn.SUBJECT_SEX.eq(2).to_numpy(float)
    totals = defaultdict(lambda: np.zeros(8))
    failures = 0
    for node in nodes:
        x = np.column_stack([np.ones(len(rows)), (age - 60) / 10, sex, thickness[rows, node]])
        for depth in range(base.N_DEPTHS):
            y = md[rows, node * base.N_DEPTHS + depth].astype(float)
            if family == "D":
                y[y <= 0] = np.nan
            all_cn = np.ones(len(rows), dtype=bool)
            _, raw = warped_delta.score(y, x, all_cn)
            selected = np.full(len(rows), np.nan)
            eligible = np.isfinite(raw)
            if family == "D":
                _, selected = warped_delta.score(np.log(y), x, all_cn)
            else:
                from analysis_results.figure6_new.compare_loo_models import fit_warped_z

                for i in np.flatnonzero(eligible):
                    train = np.isfinite(y) & np.isfinite(x).all(axis=1)
                    train[i] = False
                    try:
                        selected[i], *_ = fit_warped_z(
                            y[train], sex[train], x[train, 3], y[i], sex[i], x[i, 3],
                            "figure6_stage2_r1", age_train=age[train], age_test=age[i],
                        )
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                        failures += 1
            common = eligible & np.isfinite(selected)
            bands = ["all", *(b for b, depths in base.DEPTH_BANDS.items() if depth in depths)]
            for band in bands:
                accumulate(totals, ("raw_MD", "CN", band, "predictive"), raw[common])
                accumulate(totals, (family, "CN", band, "predictive"), selected[common])
    return totals, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--family", choices=("B", "D"), help="Override only for smoke")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    started = time.time()
    inputs = ROOT / "task2"
    paths = [inputs / "delta_mll.csv", inputs / "calibration.csv"]
    if args.mode == "smoke":
        family = args.family or "D"
        out = ROOT / f"stage2_r1_smoke_{family}"
        nodes = [int(pd.read_csv(base.FIGURE6_ROOT / "smoke_nodes.csv").node_index.iloc[0])]
        paths = [base.FIGURE6_ROOT / "smoke_nodes.csv"]
        n_shards = 1
        index = 0
    else:
        if args.family or (not args.summarize and (args.shard is None or not 0 <= args.shard < N_SHARDS)):
            parser.error("Full mode selects the family from R1 and requires a valid shard or --summarize")
        family = select_family(*(pd.read_csv(p) for p in paths))
        smoke_metadata = ROOT / f"stage2_r1_smoke_{family}" / "run_metadata.json"
        if not smoke_metadata.is_file():
            raise RuntimeError(f"Smoke calibration must complete before running family {family}")
        out = ROOT / "stage2_r1"
        n_shards = N_SHARDS
        index = args.shard
        nodes = [] if args.summarize else range(index * CHUNK, min((index + 1) * CHUNK, base.N_NODES))
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        totals, failures = calibrate(nodes, family)
        keys = sorted(totals)
        part = shards / f"{index:04d}.npz"
        tmp = part.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, keys=np.array(keys), values=np.array([totals[k] for k in keys]),
                            family=family, failures=failures)
        tmp.replace(part)
    if args.mode == "full" and not args.summarize:
        return
    totals = defaultdict(lambda: np.zeros(8))
    failures = 0
    for i in range(n_shards):
        with np.load(shards / f"{i:04d}.npz", allow_pickle=False) as part:
            if part["family"].item() != family:
                raise ValueError("Shard family differs from R1")
            for key, values in zip(part["keys"], part["values"], strict=True):
                totals[tuple(key)] += values
            failures += int(part["failures"])
    summary = table(totals)
    if not len(summary) or not summary.n.gt(0).all():
        raise ValueError("No valid matched predictions for at least one depth band")
    summary.to_csv(out / "calibration.csv", index=False)
    metadata_source = ROOT / "task1" / "run_metadata.json"
    with metadata_source.open() as stream:
        shared = json.load(stream)["inputs"]
    paths += [metadata_source]
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": shared + [{"path": str(p), "sha256": base.sha256(p)} for p in paths],
        "parameters": {"mode": args.mode, "family": family, "shards": n_shards,
                       "warped_fit_failures": failures, "cohort": "older CN, MD LOO"},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "pcntoolkit")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
