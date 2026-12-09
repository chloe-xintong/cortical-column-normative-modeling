"""Exploratory A/D comparison on matched young-CN LOO observations."""
import argparse
import json
import subprocess
import time
from collections import defaultdict
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.stats import t

from analysis_results.figure6_modeling.task1 import accumulate, table
from analysis_results.figure6_new import run_young_reference as base, warped_delta


def loo(y, design, log=False):
    z = np.full(len(y), np.nan)
    nll = z.copy()
    valid = np.isfinite(y) & (y > 0) & np.isfinite(design).all(axis=1)
    x = design[valid]
    df = len(x) - 1 - x.shape[1]
    if len(x) < 11 or np.linalg.matrix_rank(x) != x.shape[1]:
        return z, nll
    response = np.log(y[valid]) if log else y[valid]
    inverse = np.linalg.pinv(x)
    r = response - x @ (inverse @ response)
    complement = 1 - np.einsum("ij,ji->i", x, inverse)
    with np.errstate(divide="ignore", invalid="ignore"):
        deleted_var = (r @ r - r**2 / complement) / df
        scale = np.sqrt(deleted_var / complement)
        statistic = r / (complement * scale)
        loss = -t.logpdf(statistic, df) + np.log(scale) + (response if log else 0)
    keep = (complement > 1e-10) & (scale > 0) & np.isfinite(loss)
    indices = np.flatnonzero(valid)[keep]
    z[indices] = base.predictive_z(statistic[keep], df)
    nll[indices] = loss[keep]
    return z, nll


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    started = time.time()
    young, _, _, md, thickness, _, _ = warped_delta.inputs()
    rows = young.matrix_row_index.to_numpy(int)
    sex = young.SUBJECT_SEX.eq(2).to_numpy(float)
    folder = base.REPO / "analysis_results/figure6_modeling/outputs"
    smoke = base.FIGURE6_ROOT / "smoke_nodes.csv"
    nodes = pd.read_csv(smoke).node_index.unique()[:4] if args.mode == "smoke" else range(base.N_NODES)
    md = np.asarray(md[rows]).reshape(len(rows), base.N_NODES, base.N_DEPTHS)
    losses = np.zeros((len(rows), 2))
    counts = np.zeros(len(rows), dtype=int)
    totals = defaultdict(lambda: np.zeros(8))
    for node in nodes:
        x = np.column_stack([np.ones(len(rows)), sex, thickness[rows, node]])
        for d in range(base.N_DEPTHS):
            scores = [loo(md[:, node, d].astype(float), x, log) for log in (False, True)]
            common = np.logical_and.reduce([np.isfinite(value) for pair in scores for value in pair])
            counts += common
            for k, (z, nll) in enumerate(scores):
                losses[common, k] += nll[common]
                for band in ("all", *(b for b, depths in base.DEPTH_BANDS.items() if d in depths)):
                    accumulate(totals, ("AD"[k], "CN", band, "predictive"), z[common])
    if not counts.all():
        raise RuntimeError("Missing all paired predictions for at least one participant")
    out = folder / ("interim_ad" if args.mode == "full" else "interim_ad_smoke")
    out.mkdir(parents=True, exist_ok=True)
    participant = pd.DataFrame(losses / counts[:, None], columns=["A", "D"])
    participant.insert(0, "subject_id", young.subject_id)
    participant["n_common"] = counts
    participant.to_csv(out / "participant_mll.csv", index=False)
    diff = (participant.D - participant.A).to_numpy()
    sample = np.random.default_rng(196).integers(len(rows), size=(10000, len(rows)))
    low, high = np.quantile(diff[sample].mean(axis=1), [0.025, 0.975])
    pd.DataFrame([{"contrast": "D-A", "delta_mll": diff.mean(), "ci_low": low, "ci_high": high}]).to_csv(
        out / "delta_mll.csv", index=False
    )
    table(totals).to_csv(out / "calibration.csv", index=False)
    (out / "README.md").write_text(
        "# Exploratory interim A/D comparison\n\n"
        "This analysis does not determine R1. The formal R1 comparison uses the full output of job 368976.\n\n"
        "A and D use jointly valid held-out observations and predictive Student t densities on the raw MD scale. "
        "The D density includes the 1/MD Jacobian. MLL is mean negative log predictive density.\n\n"
        "The prior compare_loo_models.py run exported calibration and warp diagnostics, with no original-MD "
        "predictive densities or participant-level MLL for B. D-B is unavailable here and B was not refit.\n",
        encoding="utf-8",
    )
    inputs = json.loads((folder / "task1/run_metadata.json").read_text())["inputs"]
    if args.mode == "smoke":
        inputs.append({"path": str(smoke), "sha256": base.sha256(smoke)})
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": inputs,
        "parameters": {"mode": args.mode, "nodes": len(nodes), "seed": 196, "bootstrap_n": 10000},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
