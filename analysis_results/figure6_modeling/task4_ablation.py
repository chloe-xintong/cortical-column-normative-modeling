"""Nested thickness ablation for M00/M01, on matched held-out positions."""
import argparse
import subprocess
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.task4_nested import GRID, ROOT, evaluate, inputs
from analysis_results.figure6_new import run_young_reference as base


def candidate_loss(fit, grid, weights, y, x):
    return np.stack([
        evaluate(fit if b == 0 else task4.pool_with_weights(fit, weights[b], intercept), y, x)[0]
        for b, intercept in grid
    ])


def ablation_fold(outer, y, x, grid, weights, inner_ids):
    training = np.arange(len(y)) != outer
    inner_losses = []
    for i in inner_ids:
        keep = training & (np.arange(len(y)) != i)
        fit = task4.fit_profiles(y[keep], x[keep], "log")
        losses = candidate_loss(fit, grid, weights, y[i:i+1], x[i:i+1])
        common = np.isfinite(losses).all(axis=0)
        if not common.any():
            raise ValueError(f"Empty inner comparison for fold {outer}, participant {i}")
        inner_losses.append(losses[:, common].mean(axis=1))
    choice = int(np.argmin(np.mean(inner_losses, axis=0)))
    fit = task4.fit_profiles(y[training], x[training], "log")
    loss = candidate_loss(fit, [grid[0], grid[choice]], weights,
                          y[outer:outer+1], x[outer:outer+1])
    return loss, choice


def contrasts(frame):
    rows = []
    for (model, band), part in frame.groupby(["model", "band"]):
        difference = (part.with_thickness - part.without_thickness).to_numpy()
        if not np.isfinite(difference).all():
            raise ValueError(f"Nonfinite paired MLL for {model}/{band}")
        samples = np.random.default_rng(196).integers(len(part), size=(10000, len(part)))
        lo, hi = np.quantile(difference[samples].mean(axis=1), [.025, .975])
        rows.append((model, band, difference.mean(), lo, hi, len(part)))
    return pd.DataFrame(rows, columns=["model", "band", "delta_mll_with_minus_without",
                                       "ci_low", "ci_high", "n_participants"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    ids, nodes, y, x, graph, _, paths, _ = inputs(smoke)
    # Restrict the ablation to observations eligible for both designs.
    y[~np.isfinite(x).all(axis=-1)] = np.nan
    x = x[..., :2]
    grid = [GRID[0], (8., False), (8., True)] if smoke else GRID
    out = ROOT / ("task4_ablation_smoke" if smoke else "task4_ablation")
    full = ROOT / ("task4_nested_smoke" if smoke else "task4_log")
    (out / "shards").mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        i = 0 if smoke else args.fold
        if i is None or not 0 <= i < len(ids):
            parser.error("Full fitting requires a fold from 0 through 36")
        inner = np.flatnonzero(np.arange(len(ids)) != i)
        weights = {b: task4.kernel_weights(graph, b, nodes)[:, nodes]
                   for b in sorted({b for b, _ in grid if b > 0})}
        without, choice = ablation_fold(i, y, x, grid, weights, inner[:2] if smoke else inner)
        temporary = out / "shards" / f"{i:02d}.tmp.npz"
        np.savez_compressed(temporary, loss=without, choice=choice, subject=ids[i])
        temporary.replace(out / "shards" / f"{i:02d}.npz")
        if not smoke:
            return
    rows, choices = [], []
    used = []
    for i, subject in enumerate(ids[:1] if smoke else ids):
        filename = f"{i:02d}.npz"
        left, right = full / "shards" / filename, out / "shards" / filename
        used.extend([left, right])
        with np.load(left, allow_pickle=False) as with_data, np.load(right, allow_pickle=False) as without_data:
            if any(p["subject"].item() != subject for p in (with_data, without_data)):
                raise ValueError("Held-out identities differ")
            with_loss, without_loss = with_data["loss"][:2], without_data["loss"]
            choices.append((subject, *grid[without_data["choice"].item()]))
        for j, model in enumerate(("M00", "M01")):
            for band, depths in {"all": range(21), **base.DEPTH_BANDS}.items():
                a, b = with_loss[j][:, list(depths)], without_loss[j][:, list(depths)]
                valid = np.isfinite(a) & np.isfinite(b)
                rows.append((subject, model, band, int(valid.sum()), a[valid].mean(), b[valid].mean()))
    frame = pd.DataFrame(rows, columns=["subject_id", "model", "band", "n_common",
                                       "with_thickness", "without_thickness"])
    frame.to_csv(out / "participant_mll.csv", index=False)
    contrasts(frame).to_csv(out / "delta_mll.csv", index=False)
    pd.DataFrame(choices, columns=["subject_id", "bandwidth_mm", "pool_intercept"]).to_csv(
        out / "selected_bandwidths_without_thickness.csv", index=False)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in dict.fromkeys(paths + used)],
        "parameters": {"mode": args.mode, "scale": "log", "grid": grid, "seed": 196,
                       "bootstrap_n": 10000, "nodes": len(nodes), "decision_role": "descriptive"},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "nibabel")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
