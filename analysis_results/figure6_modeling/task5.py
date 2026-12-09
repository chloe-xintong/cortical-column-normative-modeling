"""Task 5 learning curve in older controls: M00 versus M01u-type spatial pooling.

Older CN (n = 156), log MD ~ age + sex + thickness, covariates centred per node.
Outer: the shared age- and sex-stratified five folds (seed 196) as fixed test sets.
For each outer fold, training subsamples of n_train in {37, 60, 100} (20 repeats)
plus the full training folds (one fit). Within each training set the M01u
bandwidth (intercept unpooled, slopes and log variance pooled, no variance
correction; amendment A1) is chosen by an inner five-fold CV over the
preregistered grid. b = 0 is M00.
"""
import argparse
import json
import subprocess
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.stage2_r1 import cohort_folds
from analysis_results.figure6_modeling.task4_nested import inputs as young_inputs
from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
SEED = 196
BANDWIDTHS = (0., 3., 5., 8., 12., 16., 24.)
SIZES = (37, 60, 100, "all")
REPEATS = 20
INNER_FOLDS = 5
BANDS = {"all": tuple(range(21)), **base.DEPTH_BANDS}
MODELS = ("M00", "M01u")


def units(sizes=SIZES, repeats=REPEATS, folds=range(5)):
    return [(f, s, r) for f in folds for s in sizes
            for r in (range(1) if s == "all" else range(repeats))]


def subsample(pool, size, fold, repeat):
    pool = np.asarray(pool)
    if size == "all":
        return np.sort(pool)
    if size > len(pool):
        raise ValueError("Training subsample larger than the training folds")
    rng = np.random.default_rng([SEED, fold, int(size), repeat])
    return np.sort(rng.choice(pool, size=size, replace=False))


def inner_split(n, fold, size, repeat, k=INNER_FOLDS):
    key = 0 if size == "all" else int(size)
    rng = np.random.default_rng([SEED, fold, key, repeat, 1])
    labels = np.arange(n) % k
    return rng.permutation(labels)


def targets_arrays(smoke):
    """Older-CN log-MD-ready arrays, aligned with the task 4 graph and node order."""
    _, nodes_sel, _, _, graph, _, paths, nodes = young_inputs(smoke)
    _, targets, _, md, thick, md7, thick7 = warped_delta.inputs()
    cn, age, sex, folds = cohort_folds(targets)
    rows = np.flatnonzero(cn)
    y = np.full((len(rows), len(nodes_sel), base.N_DEPTHS), np.nan)
    th = np.full((len(rows), len(nodes_sel)), np.nan)
    sub = targets.iloc[rows].reset_index(drop=True)
    columns = (nodes_sel[:, None] * base.N_DEPTHS + np.arange(base.N_DEPTHS)).ravel()
    for source, mmd, mth in (("figure5_6", md, thick), ("figure7", md7, thick7)):
        mask = sub.matrix_source.eq(source).to_numpy()
        r = sub.loc[mask, "matrix_row_index"].astype(int).to_numpy()
        if not len(r):
            continue
        y[mask] = np.asarray(mmd[r][:, columns], dtype=float).reshape(len(r), len(nodes_sel), -1)
        th[mask] = np.asarray(mth[r][:, nodes_sel], dtype=float)
    y[~(np.isfinite(y) & (y > 0)).all(axis=-1)] = np.nan       # complete, positive profiles
    x = np.stack(np.broadcast_arrays(
        np.ones((len(rows), 1)), ((age[rows] - 60) / 10)[:, None], (sex[rows] == 2)[:, None], th,
    ), axis=-1).astype(float)
    paths += [base.FIGURE7_ROOT / "inputs" / n for n in (
        "X_figure7_ico4_md.npy", "X_figure7_local_freesurfer_thickness.npy")]
    return sub.subject_id.to_numpy(str), folds[rows], nodes_sel, y, x, graph, paths


def neg_log_density(fit, y, x):
    """Pointwise original-MD negative log predictive density (participant x node x depth)."""
    location, scale2, df = task4.predict_depths(fit, x)
    logy = task4.transform_profiles(y, "log")
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.sqrt(scale2)
        return -t.logpdf((logy - location) / s, df) + np.log(s) + logy


def grid_fits(y, x, weights, bandwidths):
    fit = task4.fit_profiles(y, x, "log", centered=True)
    return [fit if b == 0 else task4.pool_with_weights(fit, weights[b], False, "none")
            for b in bandwidths]


def select_bandwidth(y, x, weights, bandwidths, labels):
    """Inner K-fold CV: mean held-out NLL on positions finite for every option."""
    total = np.zeros(len(bandwidths))
    count = 0
    for k in np.unique(labels):
        train, test = labels != k, labels == k
        losses = np.stack([neg_log_density(f, y[test], x[test])
                           for f in grid_fits(y[train], x[train], weights, bandwidths)])
        common = np.isfinite(losses).all(axis=0)
        total += np.where(common, losses, 0).sum(axis=(1, 2, 3))
        count += common.sum()
    if not count:
        raise RuntimeError("No common inner support")
    scores = total / count
    return int(np.argmin(scores)), scores


def run_unit(unit, ids, folds, y, x, weights, bandwidths):
    fold, size, repeat = unit
    train = subsample(np.flatnonzero(folds != fold), size, fold, repeat)
    test = np.flatnonzero(folds == fold)
    labels = inner_split(len(train), fold, size, repeat)
    choice, inner = select_bandwidth(y[train], x[train], weights, bandwidths, labels)
    losses = np.stack([neg_log_density(f, y[test], x[test])
                       for f in grid_fits(y[train], x[train], weights, bandwidths)])
    common = np.isfinite(losses).all(axis=0)
    losses = np.where(common, losses, np.nan)
    with np.errstate(invalid="ignore"):
        per_band = np.stack([np.nanmean(losses[..., list(d)], axis=(-2, -1)) for d in BANDS.values()],
                            axis=-1)                                    # option x participant x band
    mll = np.stack([per_band[0], per_band[choice]])                   # M00, M01u
    return {"test": test, "subjects": ids[test], "mll": mll, "choice": choice,
            "inner_scores": inner, "curve": np.nanmean(per_band, axis=1), "n_train": len(train)}


def paired_ci(diff, seed=SEED, draws=10000):
    index = np.random.default_rng(seed).integers(len(diff), size=(draws, len(diff)))
    return np.quantile(diff[index].mean(axis=1), [.025, .975])


def summarize(out, unit_list, bandwidths, n_subjects):
    rows, picks, curves = [], [], []
    for i, (fold, size, repeat) in enumerate(unit_list):
        with np.load(out / "shards" / f"{i:03d}.npz", allow_pickle=False) as d:
            if tuple(d["unit"]) != (str(fold), str(size), str(repeat)):
                raise ValueError("Unit identity changed")
            for m, model in enumerate(MODELS):
                for b, band in enumerate(BANDS):
                    rows.extend(zip(d["subjects"], [fold] * len(d["subjects"]), [str(size)] * len(d["subjects"]),
                                    [repeat] * len(d["subjects"]), [model] * len(d["subjects"]),
                                    [band] * len(d["subjects"]), d["mll"][m, :, b]))
            picks.append((fold, str(size), repeat, int(d["n_train"]), bandwidths[int(d["choice"])]))
            curves.extend((fold, str(size), repeat, bw, *d["curve"][j]) for j, bw in enumerate(bandwidths))
    frame = pd.DataFrame(rows, columns=["subject_id", "fold", "size", "repeat", "model", "band", "mll"])
    frame.to_csv(out / "participant_mll.csv", index=False)
    picks = pd.DataFrame(picks, columns=["fold", "size", "repeat", "n_train", "bandwidth_mm"])
    picks.to_csv(out / "selected_bandwidths.csv", index=False)
    pd.DataFrame(curves, columns=["fold", "size", "repeat", "bandwidth_mm", *BANDS]).to_csv(
        out / "test_curve_by_option.csv", index=False)
    wide = frame.pivot_table(index=["size", "repeat", "band", "subject_id"], columns="model", values="mll")
    wide["delta"] = wide["M01u"] - wide["M00"]
    repeat_means = wide.groupby(["size", "repeat", "band"]).agg(
        M00=("M00", "mean"), M01u=("M01u", "mean"), delta=("delta", "mean"), participants=("delta", "size"))
    if not (repeat_means.participants == n_subjects).all():
        raise ValueError("A repeat does not cover every older control exactly once")
    repeat_means.to_csv(out / "repeat_mll.csv")
    summary = []
    for (size, band), g in repeat_means.groupby(level=["size", "band"]):
        row = {"size": size, "band": band, "repeats": len(g), "M00": g.M00.median(),
               "M01u": g.M01u.median(), "delta_median": g.delta.median(),
               "delta_q025": g.delta.quantile(.025), "delta_q975": g.delta.quantile(.975)}
        if size == "all":
            diff = wide.loc[("all", 0, band), "delta"].to_numpy()
            row["delta_ci_low"], row["delta_ci_high"] = paired_ci(diff)
        summary.append(row)
    summary = pd.DataFrame(summary)
    order = {str(s): i for i, s in enumerate(SIZES)}
    summary = summary.sort_values(["band", "size"], key=lambda c: c.map(order) if c.name == "size" else c)
    summary.to_csv(out / "learning_curve.csv", index=False)
    counts = picks.groupby(["size", "bandwidth_mm"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=[str(s) for s in SIZES], columns=list(bandwidths)).fillna(0).astype(int)
    counts.to_csv(out / "bandwidth_counts.csv")
    top = summary.loc[summary["size"].eq("all") & summary.band.eq("all")].iloc[0]
    r5 = {"delta_mll": float(top.delta_median), "ci": [float(top.delta_ci_low), float(top.delta_ci_high)],
          "adopt_pooling": bool(top.delta_ci_high < 0)}
    base.write_json(out / "r5_decision.json", r5)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax = axes[0]
    for band, g in summary.groupby("band"):
        g = g.set_index("size").reindex([str(s) for s in SIZES])
        xs = [picks.loc[picks["size"].eq(s), "n_train"].mean() for s in g.index]
        ax.plot(xs, g.delta_median, marker="o", label=band)
        low = np.where(g.index == "all", g.delta_ci_low, g.delta_q025)
        high = np.where(g.index == "all", g.delta_ci_high, g.delta_q975)
        ax.fill_between(xs, low, high, alpha=.15)
    ax.axhline(0, color="0.4", lw=.8)
    ax.set(xlabel="Training sample size", ylabel="ΔMLL (M01u − M00)",
           title="Learning curve (median, 2.5–97.5% over repeats;\nfull training: bootstrap 95% CI)")
    ax.legend()
    counts.div(counts.sum(axis=1), axis=0).plot.bar(stacked=True, ax=axes[1], colormap="viridis")
    axes[1].set(xlabel="Training sample size", ylabel="Fraction of fits",
                title="Nested-CV selected bandwidth (mm)")
    axes[1].legend(title="bandwidth (mm)", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.savefig(out / "learning_curve.png", dpi=160)
    plt.close(fig)
    return r5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--unit", type=int)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--list-units", action="store_true")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    unit_list = units(sizes=(37, "all"), repeats=1, folds=(0,)) if smoke else units()
    if args.list_units:
        print(len(unit_list))
        return
    bandwidths = (0., 8.) if smoke else BANDWIDTHS
    out = ROOT / ("task5_smoke" if smoke else "task5")
    (out / "shards").mkdir(parents=True, exist_ok=True)
    ids, folds, nodes, y, x, graph, paths = targets_arrays(smoke)
    if len(ids) != 156:
        raise ValueError("Expected 156 older controls")
    todo = range(len(unit_list)) if smoke else ([] if args.summarize else [args.unit])
    if not smoke and not args.summarize and (args.unit is None or not 0 <= args.unit < len(unit_list)):
        parser.error(f"Full fitting requires --unit 0 through {len(unit_list) - 1}")
    if todo:
        weights = {b: task4.kernel_weights(graph, b, nodes)[:, nodes] for b in bandwidths if b > 0}
    for i in todo:
        fold, size, repeat = unit_list[i]
        result = run_unit(unit_list[i], ids, folds, y, x, weights, bandwidths)
        temporary = out / "shards" / f"{i:03d}.tmp.npz"
        np.savez_compressed(temporary, unit=np.array([fold, str(size), repeat], dtype=object).astype(str),
                            **{k: np.asarray(v) for k, v in result.items()})
        temporary.replace(out / "shards" / f"{i:03d}.npz")
    if not smoke and not args.summarize:
        return
    expected = int(np.isin(folds, sorted({f for f, _, _ in unit_list})).sum())
    r5 = summarize(out, unit_list, bandwidths, expected)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in dict.fromkeys(paths)],
        "parameters": {"mode": args.mode, "units": len(unit_list), "sizes": [str(s) for s in SIZES],
                       "repeats": REPEATS, "bandwidths": bandwidths, "inner_folds": INNER_FOLDS,
                       "seed": SEED, "bootstrap_n": 10000, "nodes": len(nodes),
                       "model": "log MD, centred, intercept unpooled, slopes + log variance pooled, "
                                "no variance correction (A1)",
                       "design": "1, (age - 60)/10, sex code 2, local thickness"},
        "r5": r5,
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "matplotlib")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
