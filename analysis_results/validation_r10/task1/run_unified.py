"""R10 task 1.3: rerun Step 1 round 2 region mean, full column and PCA-3 under the unified config.

Reuses the Step 1 feature transforms and dual Ridge
(analysis_results/representation_step1/scripts/run_analysis.py); differences
from round 2: n = 193, covariates without protocol, alpha grid 1e-3..1e3 with
endpoint expansion.
  --repeat r     one repeat (OOF predictions)
  --summarize    delta R2 with subject bootstrap; comparison with round 2
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold

REPO = Path(__file__).resolve().parents[3]
STEP1 = REPO / "analysis_results/representation_step1"
sys.path.insert(0, str(STEP1 / "scripts"))
from run_analysis import kernels, ridge_predictions  # noqa: E402

CONFIG = REPO / "analysis_results/validation_r10/unified_config.yaml"
OUT = REPO / "analysis_results/validation_r10/task1"
REPS = {"R-reg-mean": "R-reg-mean", "R-col-full": "R-col-full", "R-col-pca-3": "R-col-pca-3"}


def load():
    cohort = pd.read_csv(STEP1 / "outputs/inputs/cohort.csv", dtype={"subject_id": str})
    keep_ids = pd.read_csv(REPO / "analysis_results/figure6_modeling/outputs/depth_contrast_r9/participants.csv",
                           dtype={"subject_id": str}).subject_id
    keep = cohort.subject_id.isin(keep_ids).to_numpy()
    column = np.load(STEP1 / "outputs/inputs/column_log_profiles.npy", mmap_mode="r")
    regional = np.load(STEP1 / "outputs/inputs/regional_log_profiles.npy")
    if keep.sum() != 193:
        raise ValueError(keep.sum())
    return cohort[keep].reset_index(drop=True), np.asarray(column[keep]), regional[keep]


def alpha_grid(cfg):
    a = cfg["alpha"]
    return np.logspace(a["log10_min"], a["log10_max"], a["count"])


def select_alpha(losses_fn, grid, max_ext=2):
    """losses_fn(grid) -> inner loss per alpha; extend an endpoint optimum by one decade, at most twice."""
    ext = 0
    while True:
        loss = losses_fn(grid)
        b = int(np.argmin(loss))
        if ext >= max_ext or 0 < b < len(grid) - 1:
            return grid[b], grid, ext, b in (0, len(grid) - 1)
        step = np.log10(grid[1] / grid[0])
        lg = np.log10(grid)
        new = lg[0] - step * np.arange(2, 0, -1) if b == 0 else lg[-1] + step * np.arange(1, 3)
        grid = np.sort(10 ** np.r_[lg, new])
        ext += 1


def run_repeat(r, cfg):
    cohort, column, regional = load()
    y = cohort.age_at_scan.to_numpy(float)
    n = len(y)
    cov = np.column_stack([np.ones(n), cohort.SUBJECT_SEX.to_numpy(float) - 1, cohort.coverage_fraction])
    base_grid = alpha_grid(cfg)
    rows = []
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=20261202 + r).split(y)):
        inner = list(KFold(5, shuffle=True, random_state=20261202 + r * 101 + fold + 1).split(train))
        inner_k = [kernels(column, regional, cov, train[a])[0] for a, _ in inner]
        mats = kernels(column, regional, cov, train)[0]
        beta = np.linalg.lstsq(cov[train], y[train], rcond=None)[0]
        for name in REPS:
            def losses(grid):
                tot = np.zeros(len(grid))
                for (a, b), k in zip(inner, inner_k):
                    p, _ = ridge_predictions(k[name], y, cov, train[a], train[b], grid)
                    tot += ((p - y[train[b], None]) ** 2).sum(0)
                return tot
            alpha, grid, ext, boundary = select_alpha(losses, base_grid.copy())
            pred, edf = ridge_predictions(mats[name], y, cov, train, test, [alpha])
            for i, p in zip(test, pred[:, 0]):
                rows.append({"repeat": r, "outer_fold": fold, "subject_id": cohort.subject_id[i], "age": y[i],
                             "representation": name, "prediction": p, "baseline_prediction": cov[i] @ beta,
                             "alpha": alpha, "n_extensions": ext, "alpha_at_final_boundary": boundary})
        print(f"repeat {r} fold {fold}", flush=True)
    (OUT / "oof").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "oof" / f"repeat_{r:02d}.csv", index=False)


def summarize(cfg):
    d = pd.concat(pd.read_csv(p, dtype={"subject_id": str}) for p in sorted((OUT / "oof").glob("repeat_*.csv")))
    d["se"], d["bse"] = (d.prediction - d.age) ** 2, (d.baseline_prediction - d.age) ** 2
    d["ae"] = (d.prediction - d.age).abs()
    per = d.groupby(["representation", "subject_id"])[["se", "bse", "ae", "age"]].mean()
    rng = np.random.default_rng(cfg["inference"]["bootstrap"]["seed"])
    ids = per.loc["R-reg-mean"].index.to_numpy()
    idx = rng.integers(len(ids), size=(cfg["inference"]["bootstrap"]["repetitions"], len(ids)))
    var = per.loc["R-reg-mean"].age.var(ddof=0)
    rows, gains = [], {}
    for name in REPS:
        s = per.loc[name].loc[ids]
        g = (s.bse - s.se).to_numpy() / var
        gains[name] = g
        b = g[idx].mean(1)
        rr = d[d.representation == name].groupby("repeat").apply(lambda x: np.corrcoef(x.prediction, x.age)[0, 1])
        rows.append({"representation": name, "n": len(ids), "delta_r2": g.mean(), "ci_low": np.quantile(b, .025),
                     "ci_high": np.quantile(b, .975), "mae": s.ae.mean(), "pearson_r_mean_over_repeats": rr.mean(),
                     "fraction_folds_extended": float((d[d.representation == name].groupby(["repeat", "outer_fold"]).n_extensions.first() > 0).mean()),
                     "fraction_final_boundary": float(d[d.representation == name].groupby(["repeat", "outer_fold"]).alpha_at_final_boundary.first().mean())})
    metrics = pd.DataFrame(rows)
    comp = []
    for a, b in (("R-col-full", "R-reg-mean"), ("R-col-pca-3", "R-reg-mean"), ("R-col-pca-3", "R-col-full")):
        dd = gains[a] - gains[b]
        bb = dd[idx].mean(1)
        comp.append({"comparison": f"{a} - {b}", "estimate": dd.mean(), "ci_low": np.quantile(bb, .025),
                     "ci_high": np.quantile(bb, .975), "p_one_sided": float((bb <= 0).mean())})
    comp = pd.DataFrame(comp)
    old = pd.read_csv(STEP1 / "outputs/summary_expanded/representation_metrics.csv")
    old = old[(old.analysis == "primary") & old.representation.isin(REPS)][["representation", "delta_r2", "mae"]]
    merged = metrics.merge(old.rename(columns={"delta_r2": "round2_delta_r2", "mae": "round2_mae"}), on="representation")
    merged["delta_r2_change"] = merged.delta_r2 - merged.round2_delta_r2
    metrics.to_csv(OUT / "unified_metrics.csv", index=False)
    comp.to_csv(OUT / "unified_comparisons.csv", index=False)
    merged.to_csv(OUT / "regression_vs_round2.csv", index=False)
    print(merged.round(4).to_string()), print(comp.round(4).to_string())
    (OUT / "run_metadata.json").write_text(json.dumps({
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n": int(len(ids)), "repeats": int(d.repeat.nunique()),
    }, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    if args.summarize:
        summarize(cfg)
    else:
        run_repeat(args.repeat, cfg)
