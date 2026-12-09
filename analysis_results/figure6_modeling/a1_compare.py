"""Amendment A1: compare the uncorrected-variance M01u with M00 and the corrected-run models.

All runs share outer folds and participants, so contrasts across runs use the
same paired participant bootstrap (seed 196, 10,000 draws).
"""
import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
RUNS = {"a1": "task4_log_a1", "corrected": "task4_log_corrected"}
# Label: (run, model in that run)
MODELS = {
    "M00": ("a1", "M00"),
    "M01u": ("a1", "M01u"),             # A1 main: centred, unpooled intercept, no correction
    "M01_nocorr": ("a1", "M01"),        # pooled intercept, no correction
    "M01_corr": ("corrected", "M01"),   # pooled intercept, digamma correction
    "M01u_corr": ("corrected", "M01u"), # unpooled intercept, digamma correction
}
CONTRASTS = [("M01u", "M00"), ("M01u", "M01_corr"), ("M01u", "M01u_corr"), ("M01u", "M01_nocorr")]


def paired_bootstrap(frame, contrasts, seed=196, draws=10000):
    """frame: participant x label MLL. Returns delta, CI for each contrast."""
    frame = frame.sort_index()
    index = np.random.default_rng(seed).integers(len(frame), size=(draws, len(frame)))
    rows = []
    for left, right in contrasts:
        diff = (frame[left] - frame[right]).to_numpy()
        low, high = np.quantile(diff[index].mean(axis=1), [.025, .975])
        rows.append((f"{left}-{right}", diff.mean(), low, high))
    return pd.DataFrame(rows, columns=["contrast", "delta_mll", "ci_low", "ci_high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full",
                        help="reads finished summaries only; smoke uses the smoke runs")
    args = parser.parse_args()
    started = time.time()
    runs = ({"a1": "task4_nested_a1_smoke", "corrected": "task4_nested_corrected_smoke"}
            if args.mode == "smoke" else RUNS)
    participant = {k: pd.read_csv(ROOT / v / "participant_mll.csv") for k, v in runs.items()}
    calibration = {k: pd.read_csv(ROOT / v / "calibration.csv") for k, v in runs.items()}
    if not participant["a1"].query("model == 'M00'").set_index(["subject_id", "band"]).mll.round(10).equals(
            participant["corrected"].query("model == 'M00'").set_index(["subject_id", "band"]).mll.round(10)):
        raise ValueError("M00 differs between runs; folds or inputs changed")
    out = ROOT / ("a1_compare_smoke" if args.mode == "smoke" else "a1_compare")
    out.mkdir(parents=True, exist_ok=True)
    long = pd.concat([participant[run].query("model == @model").assign(label=label)
                      for label, (run, model) in MODELS.items()])
    mll = long.pivot_table(index=["band", "label"], values="mll", aggfunc="mean").unstack("label")["mll"]
    mll[list(MODELS)].to_csv(out / "model_mll_by_band.csv")
    deltas = []
    for band, group in long.groupby("band"):
        table = group.pivot(index="subject_id", columns="label", values="mll")
        deltas.append(paired_bootstrap(table, CONTRASTS).assign(band=band))
    pd.concat(deltas)[["band", "contrast", "delta_mll", "ci_low", "ci_high"]].to_csv(
        out / "delta_mll.csv", index=False)
    cal = pd.concat([calibration[run].query("model == @model").assign(label=label)
                     for label, (run, model) in MODELS.items()])
    cal.drop(columns=["model", "group", "z_method"]).to_csv(out / "calibration.csv", index=False)
    bandwidths = pd.read_csv(ROOT / runs["a1"] / "selected_bandwidths.csv")
    bandwidths.groupby(["model", "bandwidth_mm", "pool_intercept"]).size().rename("folds").to_csv(
        out / "a1_selected_bandwidths.csv")
    paths = [ROOT / v / f for v in runs.values()
             for f in ("participant_mll.csv", "calibration.csv", "run_metadata.json")]
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in paths],
        "parameters": {"mode": args.mode, "models": MODELS, "contrasts": CONTRASTS,
                       "seed": 196, "bootstrap_n": 10000},
        "environment": {"numpy": np.__version__, "pandas": pd.__version__},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
