"""Compare fixed-warp closed-form LOO with exact warped refits on four nodes."""
import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

from analysis_results.figure6_new import run_young_reference as base, warped_delta


def closed_loo(y, design):
    return warped_delta.score(y, design, np.ones(len(y), dtype=bool))[1]


def fixed_warp(y, sex, thickness, age):
    from pcntoolkit import BLR
    from xarray import DataArray

    continuous = np.column_stack((thickness, age))
    centered = (continuous - continuous.mean(axis=0)) / continuous.std(axis=0)
    x = np.column_stack((sex, centered))
    response = (y - y.mean()) / y.std()
    batch = DataArray(np.zeros((len(y), 1), dtype=int), dims=("observations", "batch_effect_dims"))
    model = BLR(name="figure6_fixed_warp", heteroskedastic=False, ard=False,
                optimizer="l-bfgs-b", n_iter=100, tol=1e-3,
                warp_name="WarpSinhArcsinh", warp_reparam=True)
    model.fit(DataArray(x, dims=("observations", "covariates")), batch,
              {"dummy_batch_effect": {"0": 0}}, DataArray(response, dims=("observations",)))
    warped = np.asarray(model.warp.f(response, model.gamma), dtype=float)
    if not np.isfinite(warped).all() or not np.isfinite(model.gamma).all() or not np.isfinite(model.nlZ):
        raise ValueError("Nonfinite full-cohort warp fit")
    return closed_loo(warped, np.column_stack((np.ones(len(y)), x)))


def compare_node(node):
    from analysis_results.figure6_new import compare_loo_models

    fit_warnings = []

    @contextmanager
    def capture(**kwargs):
        with warnings.catch_warnings(**kwargs) as caught:
            try:
                yield caught
            finally:
                fit_warnings.extend(str(item.message).strip() for item in caught)

    proxy = SimpleNamespace(catch_warnings=capture, simplefilter=warnings.simplefilter)

    _, targets, _, md, thickness, _, _ = warped_delta.inputs()
    cn = targets.loc[targets.diagnosis_at_scan.eq("Normal")]
    rows = cn.matrix_row_index.to_numpy(int)
    age = cn.actual_age.to_numpy(float)
    sex = cn.SUBJECT_SEX.eq(2).to_numpy(float)
    thick = thickness[rows, node].astype(float)
    records = []
    for depth in range(base.N_DEPTHS):
        y = md[rows, node * base.N_DEPTHS + depth].astype(float)
        valid = np.isfinite(y) & np.isfinite(thick)
        y, s, t, a = y[valid], sex[valid], thick[valid], age[valid]
        if len(y) < 11:
            continue
        approximate = fixed_warp(y, s, t, a)
        for i, value in enumerate(approximate):
            train = np.arange(len(y)) != i
            fit_warnings.clear()
            try:
                with patch.object(compare_loo_models, "warnings", proxy):
                    exact, *_ = compare_loo_models.fit_warped_z(
                        y[train], s[train], t[train], y[i], s[i], t[i],
                        "figure6_exact_loo", age_train=a[train], age_test=a[i],
                    )
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                exact = np.nan
            convergence = any(
                term in message.lower() for message in fit_warnings for term in (
                    "converg", "optim", "posterior estimation failed", "abnormal", "line search",
                )
            )
            records.append((node, depth, cn.subject_id.to_numpy()[valid][i], value, exact,
                            convergence, " | ".join(dict.fromkeys(fit_warnings))))
    return records


def isolated_worker(node):
    # ArviZ writes a shared warning stamp during import. One cache per worker
    # prevents concurrent imports from replacing the same temporary file.
    with tempfile.TemporaryDirectory(prefix="fig6-warp-worker-") as cache:
        os.environ["XDG_CACHE_HOME"] = cache
        os.environ["MPLCONFIGDIR"] = cache
        return compare_node(node)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke",), default="smoke")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    started = time.time()
    smoke = base.FIGURE6_ROOT / "smoke_nodes.csv"
    nodes = pd.read_csv(smoke).node_index.unique()[:4]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        records = [row for result in executor.map(isolated_worker, nodes) for row in result]
    scores = pd.DataFrame(records, columns=["node", "depth", "subject_id", "fixed_warp_z", "exact_z",
                                          "convergence_warning", "exact_fit_warnings"])
    scores["absolute_error"] = (scores.fixed_warp_z - scores.exact_z).abs()
    if not scores.absolute_error.notna().any():
        raise RuntimeError("No matched finite z scores")
    out = base.REPO / "analysis_results/figure6_modeling/outputs/warp_loo_diagnostic_smoke"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "scores.csv", index=False)
    summary = scores.groupby("node").absolute_error.agg(["size", "count", "median", "max"])
    summary.loc["all"] = [len(scores), scores.absolute_error.count(),
                          scores.absolute_error.median(), scores.absolute_error.max()]
    summary.to_csv(out / "summary.csv")
    diagnostic_tables(scores, out)
    with (out.parent / "task1" / "run_metadata.json").open() as stream:
        inputs = json.load(stream)["inputs"]
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": inputs + [{"path": str(smoke), "sha256": base.sha256(smoke)}],
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "pcntoolkit")},
        "parameters": {"mode": args.mode, "nodes": nodes.tolist(), "workers": args.workers,
                       "approximation": "all-CN warp, fixed transform, predictive t OLS LOO",
                       "comparator": "held-out CN refits of warp and BLR"},
        "started_utc_epoch": started,
        "elapsed_seconds": time.time() - started,
    })


def diagnostic_tables(scores, out):
    paired = scores.loc[scores.absolute_error.notna()].copy()
    bands = {d: b for b, depths in base.DEPTH_BANDS.items() for d in depths}
    paired["band"] = paired.depth.map(bands)
    paired["exact_abs_z"] = paired.exact_z.abs()
    outliers = paired.loc[paired.absolute_error.gt(0.5)]
    outliers.to_csv(out / "large_errors.csv", index=False)
    groups = [(band, outliers.loc[outliers.band.eq(band)]) for band in bands.values()]
    distribution = []
    for band, subset in [("all", outliers), *dict(groups).items()]:
        absolute = subset.exact_abs_z
        distribution.append({
            "band": band, "n": len(subset), "convergence_warnings": int(subset.convergence_warning.sum()),
            "any_fit_warnings": int(subset.exact_fit_warnings.ne("").sum()),
            "exact_abs_z_min": absolute.min(), "exact_abs_z_q25": absolute.quantile(.25),
            "exact_abs_z_median": absolute.median(), "exact_abs_z_q75": absolute.quantile(.75),
            "exact_abs_z_max": absolute.max(), "exact_extreme_n": int(absolute.gt(2).sum()),
        })
    pd.DataFrame(distribution).to_csv(out / "large_error_distribution.csv", index=False)
    refit = paired.fixed_warp_z.abs().gt(1.5)
    exact_flag = paired.exact_abs_z.gt(2)
    hybrid_flag = paired.fixed_warp_z.where(~refit, paired.exact_z).abs().gt(2)
    pd.DataFrame([{
        "n": len(paired), "n_refit": int(refit.sum()), "refit_fraction": refit.mean(),
        "matching_fraction": hybrid_flag.eq(exact_flag).mean(),
        "false_negative": int((~hybrid_flag & exact_flag).sum()),
        "false_positive": int((hybrid_flag & ~exact_flag).sum()),
    }]).to_csv(out / "hybrid_classification.csv", index=False)


if __name__ == "__main__":
    main()
