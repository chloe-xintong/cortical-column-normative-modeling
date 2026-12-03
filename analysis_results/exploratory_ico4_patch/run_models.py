"""SS-E1 Ridge models on ico4 patch-mean log MD, spatial_scale_unified settings (read-only import).

Representations: patch full column (4,687 x 21), patch column mean (4,687), patch
PCA-3 (training-fold basis, as representation_step1). Analyses: primary and
thickness_adjusted. Splits, covariates, 29-point alpha grid, training-mean
imputation and transforms come from spatial_scale_unified/scripts/common.py.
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
from scipy.linalg import eigh

REPO = Path(__file__).resolve().parents[2]
SSU = REPO / "analysis_results/spatial_scale_unified"
sys.path.insert(0, str(SSU / "scripts"))
from common import cohort, covariates, splits, streaming_kernel, ridge_predictions, transform  # noqa: E402

OUT = REPO / "analysis_results/exploratory_ico4_patch"
REPS = ("patch_full", "patch_colmean", "patch_pca3")
ALPHAS = np.logspace(-6, 8, 29)


def kernel(rep, x, xm, cov, train):
    if rep == "patch_full":
        return streaming_kernel(x, cov, train)
    if rep == "patch_colmean":
        return streaming_kernel(xm, cov, train)
    z = transform(x.reshape(len(x), -1, 21), cov, train)
    prof = z[train].reshape(-1, 21)
    vals, vecs = eigh(prof.T @ prof / len(prof))
    s = z @ vecs[:, ::-1][:, :3]
    flat = s.reshape(len(s), -1)
    return flat @ flat.T


def run(repeat):
    c = cohort()
    x = np.load(OUT / "features/X_ico4_patchmean_log.npy")
    assert x.shape == (196, 4687 * 21)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            xm = np.nanmean(x.reshape(196, -1, 21), axis=2)
    y = c.age_at_scan.to_numpy(float)
    rows = []
    for analysis in ("primary", "thickness_adjusted"):
        cov = covariates(c, analysis)
        for fold in range(5):
            train, test, inner = splits(c, repeat, fold)
            ik = [{r: kernel(r, x, xm, cov, it) for r in REPS} for it, _ in inner]
            ok = {r: kernel(r, x, xm, cov, train) for r in REPS}
            base = cov[test] @ np.linalg.lstsq(cov[train], y[train], rcond=None)[0]
            for r in REPS:
                loss = np.zeros(len(ALPHAS))
                for (it, iv), k in zip(inner, ik):
                    p, _ = ridge_predictions(k[r], y, cov, it, iv, ALPHAS)
                    loss += ((p - y[iv, None]) ** 2).sum(0)
                b = int(np.argmin(loss))
                p, edf = ridge_predictions(ok[r], y, cov, train, test, [ALPHAS[b]])
                rows.append(pd.DataFrame({"subject_id": c.subject_id.iloc[test].to_numpy(), "age": y[test],
                                          "prediction": p[:, 0], "baseline_prediction": base, "repeat": repeat,
                                          "outer_fold": fold, "analysis": analysis, "representation": r,
                                          "alpha": ALPHAS[b], "alpha_at_lower": b == 0,
                                          "alpha_at_upper": b == len(ALPHAS) - 1, "effective_df": edf[0]}))
            print(f"repeat {repeat} {analysis} fold {fold}", flush=True)
    (OUT / "models").mkdir(exist_ok=True)
    pd.concat(rows).to_csv(OUT / "models" / f"oof_repeat_{repeat:02d}.csv", index=False)
    (OUT / "models" / f"run_metadata_repeat_{repeat:02d}.json").write_text(json.dumps({
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "ssu_config_sha256": hashlib.sha256((SSU / "config.json").read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "features_sha256": hashlib.sha256((OUT / "features/X_ico4_patchmean_log.npy").read_bytes()).hexdigest(),
        "repeat": repeat, "n": 196, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, required=True)
    run(ap.parse_args().repeat)
