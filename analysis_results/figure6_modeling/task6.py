"""Task 6: final T-layer and Z-layer outputs with the A1 models.

T layer: young-CN reference (n = 37), log MD ~ sex + thickness, centred per node,
bandwidth 5 mm (chosen in 37/37 nested LOO folds and by full-sample LOO), no
variance correction. Main model M01u (intercept unpooled); M01 (intercept
pooled) is generated alongside for R6. Targets: 156 older CN, 18 MCI, 6 AD,
scored with the predictive t formula; young CN carry their nested-LOO T.

Z layer (R5: pooling adopted): older CN, log MD ~ age + sex + thickness,
centred per node, M01u-type pooling with bandwidth chosen by inner five-fold
CV within each training set. Older CN are scored out of fold (shared stratified
five folds, seed 196); patients by the fit to all 156 older CN.
"""
import argparse
import subprocess
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel.freesurfer as fs
import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.smoothing_bias import SURF
from analysis_results.figure6_modeling.stage2_r1 import cohort_folds
from analysis_results.figure6_modeling.task1 import accumulate, table
from analysis_results.figure6_modeling.task4_nested import inputs as young_inputs
from analysis_results.figure6_modeling.task5 import BANDWIDTHS, inner_split, select_bandwidth
from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
T_BANDWIDTH = 5.0
T_MODELS = {"M01u": False, "M01": True}            # name -> pool intercept
A1_SHARD_INDEX = {"M01u": 4, "M01": 1}              # positions in task4_log_a1 shards
BANDS = {**base.DEPTH_BANDS, "all": tuple(range(21))}
TAIL = 0.02275
Z_UNITS = 6                                         # folds 0-4 (OOF), 5 = all 156 CN for patients
# R7 mode: unit 5 uses the fixed 5 mm bandwidth (amendment A2); unit 6 is the
# fixed 3 mm A2 sensitivity fit. Other/Impaired and Unknown aged 50-78 are added.
R7_FIXED = {5: 5.0, 6: 3.0}
R7_EXTRA = {"Other/Impaired non-demented": "other_impaired_target", "Unknown": "unknown_target"}


def r7_targets(targets):
    """Append R7 cohort-C Other/Impaired and Unknown participants and cohort flags."""
    membership = pd.read_csv(ROOT / "r7_cohort/cohort_membership.csv", dtype={"subject_id": str})
    roster = pd.read_csv(base.FIGURE7_ROOT / "inputs/final_analysis_roster.csv", dtype={"subject_id": str})
    extra_ids = membership.loc[membership.cohort_C & membership.diagnosis_at_scan.isin(R7_EXTRA), "subject_id"]
    extra = roster.loc[roster.subject_id.isin(extra_ids)].copy()
    if len(extra) != len(extra_ids):
        raise ValueError("An R7 cohort-C participant is missing from the Figure 7 roster")
    extra = extra.rename(columns={"age_at_scan": "actual_age", "analysis_row_index": "matrix_row_index"})
    extra["reference_or_target"] = "target"
    extra["model_role"] = extra.diagnosis_at_scan.map(R7_EXTRA)
    extra["matrix_source"] = "figure7"
    extra["row_index"] = np.nan
    columns = list(dict.fromkeys([*targets.columns, *extra.columns]))
    out = pd.concat([targets.reindex(columns=columns), extra.reindex(columns=columns)], ignore_index=True)
    flags = membership.set_index("subject_id")[["cohort_G", "cohort_C"]]
    out["cohort_G"] = out.subject_id.map(flags.cohort_G).fillna(False).astype(bool)
    out["cohort_C"] = out.subject_id.map(flags.cohort_C).fillna(False).astype(bool)
    return out


def load(smoke, r7=False):
    """Young and target arrays on the formal node order (or four smoke nodes)."""
    young_ids, nodes, young_y, young_x, graph, _, paths, metadata = young_inputs(smoke)
    young, targets, _, md, thick, md7, thick7 = warped_delta.inputs()
    targets = targets.reset_index(drop=True)
    if r7:
        base_folds = cohort_folds(targets)[3]
        targets = r7_targets(targets)
        if not np.array_equal(cohort_folds(targets)[3][:len(base_folds)], base_folds):
            raise ValueError("Appending R7 participants changed the CN fold assignment")
        paths += [ROOT / "r7_cohort/cohort_membership.csv"]
    y = np.full((len(targets), len(nodes), base.N_DEPTHS), np.nan)
    th = np.full((len(targets), len(nodes)), np.nan)
    columns = (nodes[:, None] * base.N_DEPTHS + np.arange(base.N_DEPTHS)).ravel()
    for source, mmd, mth in (("figure5_6", md, thick), ("figure7", md7, thick7)):
        mask = targets.matrix_source.eq(source).to_numpy()
        r = targets.loc[mask, "matrix_row_index"].astype(int).to_numpy()
        if len(r):
            y[mask] = np.asarray(mmd[r][:, columns], dtype=float).reshape(len(r), len(nodes), -1)
            th[mask] = np.asarray(mth[r][:, nodes], dtype=float)
    y[~(np.isfinite(y) & (y > 0)).all(axis=-1)] = np.nan
    cn, age, sex, folds = cohort_folds(targets)
    x_t = np.stack(np.broadcast_arrays(np.ones((len(targets), 1)), (sex == 2)[:, None], th),
                   axis=-1).astype(float)
    x_z = np.stack(np.broadcast_arrays(np.ones((len(targets), 1)), ((age - 60) / 10)[:, None],
                                       (sex == 2)[:, None], th), axis=-1).astype(float)
    paths += [base.FIGURE7_ROOT / "inputs" / n for n in (
        "X_figure7_ico4_md.npy", "X_figure7_local_freesurfer_thickness.npy")]
    return dict(young_ids=young_ids, nodes=nodes, young_y=young_y, young_x=young_x, graph=graph,
                metadata=metadata.iloc[nodes].reset_index(drop=True), targets=targets, y=y,
                x_t=x_t, x_z=x_z, cn=cn, folds=folds, paths=paths)


def predictive_scores(fit, y, x):
    location, scale2, df = task4.predict_depths(fit, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = (task4.transform_profiles(y, "log") - location) / np.sqrt(scale2)
        return base.predictive_z(statistic, df)


def z_unit(unit, data, weights, bandwidths, fixed=None, pool_intercept=False):
    """Fit one Z-layer training set; return scored target rows, z and selection.

    fixed maps a unit to a bandwidth that overrides the inner-CV choice (A2); the
    inner CV is still run and recorded.
    """
    cn, folds = data["cn"], data["folds"]
    fixed = fixed or {}
    if unit < 5:
        train, test = np.flatnonzero(cn & (folds != unit)), np.flatnonzero(cn & (folds == unit))
    else:
        train, test = np.flatnonzero(cn), np.flatnonzero(~cn)
    y, x = data["y"], data["x_z"]
    labels = inner_split(len(train), min(unit, 5), "all", 0)    # Task 5 seeds for full training sets
    choice, inner = select_bandwidth(y[train], x[train], weights, bandwidths, labels)
    fit = task4.fit_profiles(y[train], x[train], "log", centered=True)
    b = fixed.get(unit, bandwidths[choice])
    if b > 0:
        fit = task4.pool_with_weights(fit, weights[b], pool_intercept, "none")
    return test, predictive_scores(fit, y[test], x[test]), b, inner, len(train)


def burden_rows(z, roster, threshold_low=-2., threshold_high=2.):
    """Figure 7 burden columns per participant, overall and per depth band."""
    total, banded = [], []
    for name, depths in BANDS.items():
        zz = z[:, :, list(depths)].reshape(len(z), -1)
        valid = np.isfinite(zz)
        pos = (valid & (zz > threshold_high)).sum(1)
        neg = (valid & (zz < threshold_low)).sum(1)
        n = valid.sum(1)
        frame = roster.copy()
        frame["n_valid_positions"] = n
        frame["n_positive_z_gt_2"] = pos
        frame["n_negative_z_lt_minus_2"] = neg
        frame["n_total_abs_z_gt_2"] = pos + neg
        with np.errstate(invalid="ignore", divide="ignore"):
            frame["positive_deviation_burden"] = pos / n
            frame["negative_deviation_burden"] = neg / n
            frame["total_deviation_burden"] = (pos + neg) / n
        if name == "all":
            total.append(frame)
        else:
            frame.insert(len(roster.columns), "depth_band", name)
            frame.insert(len(roster.columns) + 1, "depth_indices", f"{depths[0]}-{depths[-1]}")
            banded.append(frame)
    return total[0], pd.concat(banded, ignore_index=True)


def distribution(z, groups, label):
    rows = []
    for group in pd.unique(groups):
        rows_g = z[groups == group]
        for band, depths in BANDS.items():
            v = rows_g[:, :, list(depths)].ravel()
            v = v[np.isfinite(v)]
            rows.append({"model": label, "group": group, "band": band, "participants": len(rows_g),
                         "mean": v.mean(), "sd": v.std(ddof=1), "q025": np.quantile(v, .025),
                         "median": np.median(v), "q975": np.quantile(v, .975),
                         "frac_gt_2": np.mean(v > 2), "frac_lt_minus_2": np.mean(v < -2)})
    return rows


def band_mean_maps(z):
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {b: np.nanmean(z[:, :, list(d)], axis=(0, 2)) for b, d in BANDS.items()}


def draw_t_maps(maps, metadata, path):
    coordinates = {h: fs.read_geometry(SURF / f"{h}.white")[0] for h in ("lh", "rh")}
    panels = [("M01u", maps["M01u"]), ("M01", maps["M01"]),
              ("M01 − M01u", {b: maps["M01"][b] - maps["M01u"][b] for b in BANDS})]
    fig, axes = plt.subplots(len(BANDS), 6, figsize=(18, 10.5), constrained_layout=True)
    finite = np.concatenate([np.r_[maps["M01u"][b], maps["M01"][b]] for b in BANDS])
    limit = np.nanquantile(np.abs(finite), .98)
    diff = np.concatenate([p[1][b] for p in panels[2:] for b in BANDS])
    dlimit = max(np.nanquantile(np.abs(diff), .98), 1e-6)
    for i, band in enumerate(BANDS):
        for j, (title, values) in enumerate(panels):
            lim = dlimit if j == 2 else limit
            for k, (hemi, vertices) in enumerate(coordinates.items()):
                ax = axes[i, 2 * j + k]
                ax.scatter(vertices[:, 1], vertices[:, 2], color="0.88", s=2)
                mask = metadata.hemisphere.eq(hemi).to_numpy()
                xyz = vertices[metadata.loc[mask, "ico_node_id"].to_numpy(int)]
                art = ax.scatter(xyz[:, 1], xyz[:, 2], c=values[band][mask], cmap="coolwarm",
                                 vmin=-lim, vmax=lim, s=6)
                ax.set(title=f"{band} | {title} | {hemi}", aspect="equal")
                ax.axis("off")
            if i == len(BANDS) - 1:
                fig.colorbar(art, ax=axes[:, 2 * j:2 * j + 2], location="bottom", shrink=.6,
                             label="mean T, older CN" if j < 2 else "difference in mean T")
    fig.suptitle("Fig 6C: depth-band mean T in older CN (young reference, 5 mm)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def positions_table(nodes):
    meta = pd.read_csv(base.FIGURE6_ROOT / "ico4_node_depth_metadata.csv")
    node_meta = pd.read_csv(base.FIGURE6_ROOT / "ico4_node_metadata.csv").sort_values("node_index")
    rows = []
    for j, node in enumerate(nodes):
        n = node_meta.iloc[node]
        for d in range(base.N_DEPTHS):
            band = next(b for b, ds in base.DEPTH_BANDS.items() if d in ds)
            rows.append((j, d, int(node), n.hemisphere, int(n.ico_node_id), int(n.fsaverage_vertex_id),
                         n.dk_label_name, d / 20, band, int(node) * base.N_DEPTHS + d))
    out = pd.DataFrame(rows, columns=["node_position", "depth_index", "node_index", "hemisphere",
                                      "ico_node_id", "fsaverage_vertex_id", "dk_label_name",
                                      "depth_fraction", "depth_band", "feature_index"])
    if len(meta) != base.N_NODES * base.N_DEPTHS:
        raise ValueError("Unexpected node-depth metadata size")
    return out


def metadata_json(out, args, started, paths, extra):
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in dict.fromkeys(paths)],
        "parameters": {"mode": args.mode, "stage": args.stage, **extra},
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "nibabel", "matplotlib")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


def roster_frame(targets, cn, folds):
    roster = targets.copy()
    roster.insert(0, "output_row_index", np.arange(len(roster)))
    # Figure 7 column names.
    roster.insert(0, "analysis_row_index", np.arange(len(roster)))
    if "age_at_scan" in roster:
        if not np.allclose(roster.age_at_scan, roster.actual_age):
            raise ValueError("age_at_scan and actual_age disagree")
    else:
        roster["age_at_scan"] = roster.actual_age
    roster["z_scoring"] = np.where(cn, "older_cn_oof", "nonreference_full_cn_fit")
    roster["z_outer_fold"] = np.where(cn, folds, -1)
    return roster


def run_t(data, out, smoke):
    young_ids = data["young_ids"]
    nodes = data["nodes"]
    weights = task4.kernel_weights(data["graph"], T_BANDWIDTH, nodes)[:, nodes]
    fit = task4.fit_profiles(data["young_y"], data["young_x"], "log", centered=True)
    targets = {}
    for name, pooled in T_MODELS.items():
        model = task4.pool_with_weights(fit, weights, pooled, "none")
        targets[name] = predictive_scores(model, data["y"], data["x_t"]).astype(np.float32)
        np.save(out / f"target_t_{name}.npy", targets[name])
    shards = sorted((ROOT / "task4_log_a1" / "shards").glob("[0-9][0-9].npz"))
    young = {name: np.full((len(young_ids), len(nodes), base.N_DEPTHS), np.nan, np.float32) for name in T_MODELS}
    for i, path in enumerate(shards):
        with np.load(path, allow_pickle=False) as d:
            if d["subject"].item() != young_ids[i]:
                raise ValueError("Young LOO shard order changed")
            for name, j in A1_SHARD_INDEX.items():
                young[name][i] = d["z"][j][nodes]
    for name in T_MODELS:
        np.save(out / f"young_loo_t_{name}.npy", young[name])
    pd.DataFrame({"output_row_index": np.arange(len(young_ids)), "subject_id": young_ids}).to_csv(
        out / "young_roster.csv", index=False)
    group = data["targets"].diagnosis_at_scan.to_numpy()
    rows = []
    for name in T_MODELS:
        rows += distribution(targets[name], group, name)
        rows += distribution(young[name], np.full(len(young_ids), "Young CN (LOO)"), name)
    pd.DataFrame(rows).to_csv(out / "t_distribution.csv", index=False)
    maps = {name: band_mean_maps(targets[name][data["cn"]]) for name in T_MODELS}
    frame = data["metadata"][["node_index", "hemisphere", "ico_node_id", "dk_label_name"]].copy()
    for name in T_MODELS:
        for band in BANDS:
            frame[f"mean_t_{name}_{band}"] = maps[name][band]
    for band in BANDS:
        frame[f"diff_M01_minus_M01u_{band}"] = maps["M01"][band] - maps["M01u"][band]
    frame.to_csv(out / "fig6c_band_mean_t_older_cn.csv", index=False)
    draw_t_maps(maps, data["metadata"], out / "fig6c_band_mean_t_maps.png")
    roster = roster_frame(data["targets"], data["cn"], data["folds"])
    roster.to_csv(out / "participants.csv", index=False)
    positions_table(nodes).to_csv(out / "positions.csv", index=False)
    for name in T_MODELS:
        total, banded = burden_rows(targets[name], roster)
        total.to_csv(out / f"t_participant_deviation_burden_{name}.csv", index=False)
        banded.to_csv(out / f"t_participant_depth_band_deviation_burden_{name}.csv", index=False)


def run_z_summary(data, out, bandwidths, r7=False):
    n_t = len(data["targets"])
    z = np.full((n_t, len(data["nodes"]), base.N_DEPTHS), np.nan, np.float32)
    picks = []
    roles = {5: "all_156_for_nonreference" + (" (fixed 5 mm, A2)" if r7 else ""),
             6: "all_156_for_nonreference (fixed 3 mm, A2 sensitivity)"}
    for unit in range(Z_UNITS + (1 if r7 else 0)):
        with np.load(out / "shards" / f"{unit}.npz", allow_pickle=False) as d:
            if unit < Z_UNITS:
                z[d["rows"]] = d["z"]
            else:
                z_sens = np.full_like(z, np.nan)
                z_sens[d["rows"]] = d["z"]
            picks.append({"unit": unit, "role": "oof_fold" if unit < 5 else roles[unit],
                          "n_train": int(d["n_train"]), "bandwidth_mm": float(d["bandwidth"]),
                          "inner_cv_choice_mm": float(bandwidths[int(np.argmin(d["inner"]))]),
                          **{f"inner_mll_{b:g}mm": s for b, s in zip(bandwidths, d["inner"])}})
    covered = np.zeros(n_t, bool)
    for unit in range(Z_UNITS):
        with np.load(out / "shards" / f"{unit}.npz", allow_pickle=False) as d:
            if covered[d["rows"]].any():
                raise ValueError("A participant was scored twice")
            covered[d["rows"]] = True
    if not covered.all():
        raise ValueError("Not every target was scored")
    np.save(out / "z_M01u.npy", z)
    pd.DataFrame(picks).to_csv(out / "selected_bandwidths.csv", index=False)
    cn = data["cn"]
    totals = defaultdict(lambda: np.zeros(8))
    for band, depths in BANDS.items():
        accumulate(totals, ("M01u", "older_CN_OOF", band, "predictive"), z[cn][:, :, list(depths)])
    table(totals).to_csv(out / "calibration_older_cn_oof.csv", index=False)
    thresholds = []
    for band, depths in BANDS.items():
        v = z[cn][:, :, list(depths)].ravel()
        v = v[np.isfinite(v)]
        low, high = np.quantile(v, [TAIL, 1 - TAIL])
        thresholds.append({"band": band, "n_values": len(v), "lower_threshold": low,
                           "upper_threshold": high, "tail_per_side": TAIL,
                           "nominal_lower_tail": np.mean(v < -2), "nominal_upper_tail": np.mean(v > 2)})
    thresholds = pd.DataFrame(thresholds)
    thresholds.to_csv(out / "empirical_thresholds.csv", index=False)
    roster = roster_frame(data["targets"], cn, data["folds"])
    roster.to_csv(out / "participants.csv", index=False)
    positions_table(data["nodes"]).to_csv(out / "positions.csv", index=False)
    total, banded = burden_rows(z, roster)
    total.to_csv(out / "participant_deviation_burden.csv", index=False)
    banded.to_csv(out / "participant_depth_band_deviation_burden.csv", index=False)
    overall = thresholds.set_index("band").loc["all"]
    total, banded = burden_rows(z, roster, overall.lower_threshold, overall.upper_threshold)
    total.to_csv(out / "participant_deviation_burden_empirical_threshold.csv", index=False)
    banded.to_csv(out / "participant_depth_band_deviation_burden_empirical_threshold.csv", index=False)
    if r7:
        # A2 sensitivity: CN keep their OOF scores; non-reference participants use 3 mm.
        z_sens = np.where(cn[:, None, None], z, z_sens)
        np.save(out / "z_M01u_nonref_3mm.npy", z_sens)
        total, banded = burden_rows(z_sens, roster)
        total.to_csv(out / "participant_deviation_burden_nonref_3mm.csv", index=False)
        banded.to_csv(out / "participant_depth_band_deviation_burden_nonref_3mm.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--stage", choices=("t", "z", "z-summary", "all"), default="all")
    parser.add_argument("--unit", type=int)
    parser.add_argument("--z-variant", choices=("m01u", "m01"), default="m01u",
                        help="m01: intercept pooled (R7 sensitivity 6), fixed 5 mm for every unit")
    parser.add_argument("--r7", action="store_true",
                        help="R7 cohort: add Other/Impaired and Unknown 50-78; A2 fixed 5 mm (3 mm sensitivity)")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    if not smoke and args.stage == "all":
        parser.error("Full runs use --stage t, z (array) and z-summary")
    root = ROOT / (("task6_r7" if args.r7 else "task6") + ("_smoke" if smoke else ""))
    data = load(smoke, args.r7)
    expected = 220 if args.r7 else 180
    if len(data["targets"]) != expected or data["cn"].sum() != 156:
        raise ValueError(f"Expected 156 older CN and {expected} targets")
    n_units = Z_UNITS + (1 if args.r7 else 0)
    fixed = R7_FIXED if args.r7 else None
    m01 = args.z_variant == "m01"
    if m01:
        if not args.r7:
            parser.error("--z-variant m01 is defined for the R7 cohort")
        n_units, fixed = Z_UNITS, {u: 5.0 for u in range(Z_UNITS)}
    bandwidths = (0., 8.) if smoke else BANDWIDTHS
    if args.stage in ("t", "all"):
        out = root / "t_layer"
        out.mkdir(parents=True, exist_ok=True)
        run_t(data, out, smoke)
        metadata_json(out, args, started, data["paths"] + [ROOT / "task4_log_a1/run_metadata.json"],
                      {"bandwidth_mm": T_BANDWIDTH, "models": T_MODELS, "variance_correction": "none",
                       "design": "1, sex code 2, local thickness; centred per node"})
    if args.stage in ("z", "z-summary", "all"):
        out = root / ("z_layer_m01" if m01 else "z_layer")
        (out / "shards").mkdir(parents=True, exist_ok=True)
        if args.stage in ("z", "all"):
            units = range(n_units) if args.stage == "all" else [args.unit]
            if args.stage == "z" and (args.unit is None or not 0 <= args.unit < n_units):
                parser.error(f"--stage z requires --unit 0 through {n_units - 1}")
            weights = {b: task4.kernel_weights(data["graph"], b, data["nodes"])[:, data["nodes"]]
                       for b in sorted({*bandwidths, *(fixed or {}).values()}) if b > 0}
            for unit in units:
                rows, z, b, inner, n_train = z_unit(unit, data, weights, bandwidths, fixed, m01)
                tmp = out / "shards" / f"{unit}.tmp.npz"
                np.savez_compressed(tmp, rows=rows, z=z.astype(np.float32), bandwidth=b,
                                    inner=inner, n_train=n_train)
                tmp.replace(out / "shards" / f"{unit}.npz")
        if args.stage in ("z-summary", "all"):
            run_z_summary(data, out, bandwidths, args.r7 and not m01)
            metadata_json(out, args, started, data["paths"],
                          {"bandwidths": bandwidths, "inner_folds": 5, "seed": 196,
                           "variance_correction": "none", "intercept": "unpooled (M01u type)",
                           "design": "1, (age - 60)/10, sex code 2, local thickness; centred per node",
                           "empirical_tail_per_side": TAIL, "r7": args.r7, "z_variant": args.z_variant,
                           "fixed_bandwidths": fixed or {}})


if __name__ == "__main__":
    main()
