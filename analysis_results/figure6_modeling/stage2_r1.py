"""Descriptive older-CN MD calibration on the R1-selected family."""
import argparse
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from importlib.metadata import version

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.task1 import accumulate, table
from analysis_results.figure6_modeling.stage2_warp_oof import SEED, score_position, stratified_folds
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
            y[y <= 0] = np.nan
            all_cn = np.ones(len(rows), dtype=bool)
            _, raw = warped_delta.score(y, x, all_cn)
            eligible = np.isfinite(raw)
            _, selected = warped_delta.score(np.log(y), x, all_cn)
            common = eligible & np.isfinite(selected)
            bands = ["all", *(b for b, depths in base.DEPTH_BANDS.items() if depth in depths)]
            for band in bands:
                accumulate(totals, ("raw_MD", "CN", band, "predictive"), raw[common])
                accumulate(totals, (family, "CN", band, "predictive"), selected[common])
    return totals, failures


def cohort_folds(targets):
    cn = targets.diagnosis_at_scan.eq("Normal").to_numpy()
    age = targets.actual_age.to_numpy(float)
    sex = targets.SUBJECT_SEX.to_numpy(float)
    if cn.sum() != 156:
        raise ValueError("Expected 156 older controls")
    folds = np.full(len(cn), -1, dtype=int)
    folds[cn] = stratified_folds(age[cn], sex[cn])
    return cn, age, sex, folds


def calibrate_b(nodes):
    _, targets, _, md, thickness, md7, thickness7 = warped_delta.inputs()
    cn, age, sex, folds = cohort_folds(targets)
    patient_z = np.full((2, (~cn).sum(), len(nodes), base.N_DEPTHS), np.nan)
    totals = defaultdict(lambda: np.zeros(8))
    failures = 0
    for j, node in enumerate(nodes):
        local_thickness = base.extract_target_node(thickness, thickness7, targets, node, True)
        x = np.column_stack([np.ones(len(cn)), age, sex == 2, local_thickness])
        md_at_node = base.extract_target_node(md, md7, targets, node, False)
        for depth, y in enumerate(md_at_node.T):
            raw, selected, failed = score_position(y, x, folds)
            failures += failed
            patient_z[:, :, j, depth] = np.stack([raw[~cn], selected[~cn]])
            common = cn & np.isfinite(raw) & np.isfinite(selected)
            bands = ["all", *(b for b, depths in base.DEPTH_BANDS.items() if depth in depths)]
            for band in bands:
                accumulate(totals, ("raw_MD", "CN", band, "predictive"), raw[common])
                accumulate(totals, ("B", "CN", band, "predictive"), selected[common])
    return totals, failures, patient_z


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
        out = ROOT / ("stage2_r1_smoke_B_oof" if family == "B" else "stage2_r1_smoke_D")
        nodes = [int(pd.read_csv(base.FIGURE6_ROOT / "smoke_nodes.csv").node_index.iloc[0])]
        paths = [base.FIGURE6_ROOT / "smoke_nodes.csv"]
        n_shards = 1
        index = 0
    else:
        if args.family or (not args.summarize and (args.shard is None or not 0 <= args.shard < N_SHARDS)):
            parser.error("Full mode selects the family from R1 and requires a valid shard or --summarize")
        family = select_family(*(pd.read_csv(p) for p in paths))
        smoke_folder = "stage2_r1_smoke_B_oof" if family == "B" else "stage2_r1_smoke_D"
        smoke_metadata = ROOT / smoke_folder / "run_metadata.json"
        if not smoke_metadata.is_file():
            raise RuntimeError(f"Smoke calibration must complete before running family {family}")
        out = ROOT / "stage2_r1"
        n_shards = N_SHARDS
        index = args.shard
        nodes = [] if args.summarize else range(index * CHUNK, min((index + 1) * CHUNK, base.N_NODES))
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        if family == "B":
            # Concurrent toolkit imports must not share ArviZ's warning stamp.
            with tempfile.TemporaryDirectory(prefix="fig6-stage2-oof-") as cache:
                os.environ["XDG_CACHE_HOME"] = cache
                os.environ["MPLCONFIGDIR"] = cache
                totals, failures, patient_z = calibrate_b(nodes)
        else:
            totals, failures = calibrate(nodes, family)
            patient_z = np.empty(0)
        keys = sorted(totals)
        part = shards / f"{index:04d}.npz"
        tmp = part.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, keys=np.array(keys), values=np.array([totals[k] for k in keys]),
                            family=family, failures=failures, patient_z=patient_z, nodes=nodes,
                            design="5fold_OOF" if family == "B" else "LOO")
        tmp.replace(part)
    if args.mode == "full" and not args.summarize:
        return
    totals = defaultdict(lambda: np.zeros(8))
    failures = 0
    patient_parts = []
    patient_nodes = []
    for i in range(n_shards):
        with np.load(shards / f"{i:04d}.npz", allow_pickle=False) as part:
            if part["family"].item() != family:
                raise ValueError("Shard family differs from R1")
            if family == "B":
                if part["design"].item() != "5fold_OOF":
                    raise ValueError("Unexpected B shard design")
                patient_parts.append(part["patient_z"])
                patient_nodes.extend(part["nodes"].tolist())
            for key, values in zip(part["keys"], part["values"], strict=True):
                totals[tuple(key)] += values
            failures += int(part["failures"])
    summary = table(totals)
    if not len(summary) or not summary.n.gt(0).all():
        raise ValueError("No valid matched predictions for at least one depth band")
    summary.to_csv(out / "calibration.csv", index=False)
    if family == "B":
        _, targets, depth, *_ = warped_delta.inputs()
        cn, _, _, folds = cohort_folds(targets)
        targets.loc[cn, ["subject_id", "actual_age", "SUBJECT_SEX"]].assign(fold=folds[cn]).to_csv(
            out / "older_cn_folds.csv", index=False)
        targets.loc[~cn, ["subject_id", "actual_age", "SUBJECT_SEX", "diagnosis_at_scan"]].to_csv(
            out / "patient_roster.csv", index=False)
        feature_indices = np.ravel(
            np.asarray(patient_nodes)[:, None] * base.N_DEPTHS + np.arange(base.N_DEPTHS)
        )
        depth.iloc[feature_indices].to_csv(out / "patient_positions.csv", index=False)
        patient_scores = np.concatenate(patient_parts, axis=2)
        np.save(out / "patient_z_raw_MD.npy", patient_scores[0])
        np.save(out / "patient_z_B.npy", patient_scores[1])
    metadata_source = ROOT / "task1" / "run_metadata.json"
    with metadata_source.open() as stream:
        shared = json.load(stream)["inputs"]
    paths += [metadata_source]
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": shared + [{"path": str(p), "sha256": base.sha256(p)} for p in paths],
        "parameters": {"mode": args.mode, "family": family, "shards": n_shards,
                       "warped_fit_failures": failures,
                       "cohort": "older CN",
                       "cn_validation": "age/sex stratified 5-fold OOF" if family == "B" else "LOO",
                       "fold_seed": SEED if family == "B" else None,
                       "patient_training": "all 156 older CN, using available position-level data"
                       if family == "B" else None},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "pcntoolkit")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
