"""Figure 7 formal analysis per R7 (PREREGISTRATION.md, 77a7b4d; amendments A2, A3).

Deviation scores: Z layer from task6.py --r7 (older CN out of fold, all other
participants from the 156-CN fit at 5 mm). Primary burden: fraction of valid
node x depth positions with |Z| > 2.

Primary family (Holm over three p-values):
  P1a MCI vs CN, P1b AD vs CN (cohort G): burden ~ group + age + sex + coverage, OLS HC3
  P2 (cohort C): global cognition ~ standardized burden + age + sex + coverage, OLS HC3
Descriptive: unadjusted median differences with participant bootstrap 95% CI
(10,000 draws, resampling within each group, seed 196).
Secondary: outer positive burden (depths 0-6, Z > 2), same models, no correction.
Sensitivity analyses: R7 §7 items 1-7, A3 (b) protocol covariate and (c)
excluding D0029/D0267. Coverage covariate: coverage_fraction (the formal
coverage measure used for the >= 95% criterion).
"""
import argparse
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
SEED, DRAWS = 196, 10000
GROUP_FORMULA = "{y} ~ C(diagnosis_at_scan, Treatment(reference='Normal')) + age_at_scan + C(SUBJECT_SEX) + coverage_fraction"
COG_FORMULA = "global_cognition ~ burden_z + age_at_scan + C(SUBJECT_SEX) + coverage_fraction"
SEX_LABEL = {1: "male", 2: "female"}


def coefficient(model, term):
    ci = model.conf_int().loc[term]
    return {"estimate": float(model.params[term]), "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
            "p_value": float(model.pvalues[term]), "se_hc3": float(model.bse[term]), "n": int(model.nobs)}


def group_tests(frame, y, extra=""):
    data = frame.loc[frame.cohort_G].copy()
    model = smf.ols(GROUP_FORMULA.format(y=y) + extra, data=data).fit(cov_type="HC3")
    rows = {}
    for group, test in (("MCI", "P1a"), ("AD", "P1b")):
        row = coefficient(model, f"C(diagnosis_at_scan, Treatment(reference='Normal'))[T.{group}]")
        for k in ("estimate", "ci_low", "ci_high"):
            row[k + "_pp"] = 100 * row[k]
        rows[test] = row
    return rows


def cognition_test(frame, y, extra="", cohort="cohort_C", adjust_dx=False):
    data = frame.loc[frame[cohort] & frame.global_cognition.notna()].copy()
    sd = data[y].std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        raise RuntimeError(f"Cannot standardize {y}")
    data["burden_z"] = (data[y] - data[y].mean()) / sd
    formula = COG_FORMULA + extra + (" + C(diagnosis_at_scan)" if adjust_dx else "")
    model = smf.ols(formula, data=data).fit(cov_type="HC3")
    row = coefficient(model, "burden_z")
    row["burden_sd"] = float(sd)
    return {"P2": row}


def all_tests(frame, y, extra="", **cog):
    return {**group_tests(frame, y, extra), **cognition_test(frame, y, extra, **cog)}


def median_difference(frame, y, rng):
    data = frame.loc[frame.cohort_G]
    cn = data.loc[data.diagnosis_at_scan.eq("Normal"), y].to_numpy()
    rows = []
    for group in ("MCI", "AD"):
        g = data.loc[data.diagnosis_at_scan.eq(group), y].to_numpy()
        boot = (np.median(g[rng.integers(len(g), size=(DRAWS, len(g)))], axis=1)
                - np.median(cn[rng.integers(len(cn), size=(DRAWS, len(cn)))], axis=1))
        rows.append({"contrast": f"{group}-CN", "n_group": len(g), "n_cn": len(cn),
                     "median_group_pp": 100 * np.median(g), "median_cn_pp": 100 * np.median(cn),
                     "median_difference_pp": 100 * (np.median(g) - np.median(cn)),
                     "ci_low_pp": 100 * np.quantile(boot, .025), "ci_high_pp": 100 * np.quantile(boot, .975)})
    return pd.DataFrame(rows)


def load_tables(z_root, cohort_flow, protocol_path):
    roster = pd.read_csv(z_root / "participants.csv", dtype={"subject_id": str})
    flow = pd.read_csv(cohort_flow, dtype={"subject_id": str}).set_index("subject_id")
    frame = roster[["subject_id", "diagnosis_at_scan", "age_at_scan", "SUBJECT_SEX", "coverage_fraction",
                    "cohort_G", "cohort_C", "model_role"]].copy()
    frame["global_cognition"] = frame.subject_id.map(flow.Global_Cognition_Composite)
    frame["coverage_ge_0_98"] = frame.coverage_fraction >= 0.98
    protocol = pd.read_csv(protocol_path, dtype={"subject_id": str}).set_index("subject_id").protocol
    frame["protocol"] = frame.subject_id.map(protocol)
    frame["protocol_p2"] = frame.protocol.eq("P2").astype(int)
    return frame


def attach(frame, table, name, band=None, column="total_deviation_burden"):
    t = pd.read_csv(table, dtype={"subject_id": str})
    if band:
        t = t.loc[t.depth_band.eq(band)]
    return frame.assign(**{name: frame.subject_id.map(t.set_index("subject_id")[column])})


def burden_from_array(z, depths):
    zz = z[:, :, depths].reshape(len(z), -1)
    valid = np.isfinite(zz)
    return (valid & (np.abs(zz) > 2)).sum(1) / valid.sum(1)


def flatten(results, analysis):
    return [{"analysis": analysis, "test": test, **row} for test, row in results.items()]


def select_examples(frame):
    """R7 §9: cohort C, closest to the 10th/50th/90th percentile of global cognition, plus lowest AD."""
    c = frame.loc[frame.cohort_C & frame.global_cognition.notna()].sort_values("subject_id")
    picks = []
    for q in (10, 50, 90):
        target = np.percentile(c.global_cognition, q)
        distance = (c.global_cognition - target).abs()
        best = c.loc[distance.eq(distance.min())].sort_values("subject_id").iloc[0]
        picks.append({"rule": f"closest to P{q} ({target:.3f})", **best.to_dict()})
    ad = c.loc[c.diagnosis_at_scan.eq("AD")]
    worst = ad.loc[ad.global_cognition.eq(ad.global_cognition.min())].sort_values("subject_id").iloc[0]
    picks.append({"rule": "AD with the lowest global cognition", **worst.to_dict()})
    return pd.DataFrame(picks)


def figures(out, z, frame, positions, examples):
    import matplotlib
    matplotlib.use("Agg")
    from analysis_results.figure6_modeling.fig6c_bootstrap import node_figure
    nodes = positions.loc[positions.depth_index.eq(0)].sort_values("node_position").reset_index(drop=True)
    index = {s: i for i, s in enumerate(frame.subject_id)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        panels = []
        for row in examples.itertuples():
            zi = z[index[row.subject_id]]
            for band, depths in base.DEPTH_BANDS.items():
                panels.append((f"{row.subject_id} ({row.diagnosis_at_scan}, cognition {row.global_cognition:.2f}) "
                               f"| {band}: mean Z", np.nanmean(zi[:, list(depths)], axis=1), 3., "coolwarm"))
        node_figure(out / "fig7a_individual_deviation_maps.png", panels, nodes)
        panels = []
        for group in ("Normal", "MCI", "AD"):
            rows = [index[s] for s in frame.loc[frame.cohort_G & frame.diagnosis_at_scan.eq(group), "subject_id"]]
            zg = z[rows]
            for band, depths in base.DEPTH_BANDS.items():
                frac = np.nanmean(np.where(np.isfinite(zg[:, :, list(depths)]), zg[:, :, list(depths)] > 2, np.nan),
                                  axis=(0, 2))
                label = "CN" if group == "Normal" else group
                panels.append((f"{label} (n={len(rows)}) | {band}: fraction Z > 2", frac, .25, "viridis", 0.))
        node_figure(out / "fig7a_overlap_maps.png", panels, nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    z_root = ROOT / ("task6_r7_smoke" if smoke else "task6_r7")
    out = ROOT / ("fig7_r7_smoke" if smoke else "fig7_r7")
    out.mkdir(parents=True, exist_ok=True)
    zl = z_root / "z_layer"
    flow_path = base.FIGURE7_ROOT / "inputs/cohort_flow_coverage95_n313.csv"
    protocol_path = ROOT / "pre_fig7_checks/dwi_protocol_by_participant.csv"
    frame = load_tables(zl, flow_path, protocol_path)
    frame = attach(frame, zl / "participant_deviation_burden.csv", "burden")
    frame = attach(frame, zl / "participant_depth_band_deviation_burden.csv", "outer_positive", "outer",
                   "positive_deviation_burden")
    frame = attach(frame, zl / "participant_deviation_burden_empirical_threshold.csv", "burden_empirical")
    frame = attach(frame, zl / "participant_deviation_burden_nonref_3mm.csv", "burden_nonref_3mm")
    m01 = z_root / "z_layer_m01" / "participant_deviation_burden.csv"
    if m01.exists():
        frame = attach(frame, m01, "burden_m01")
    z = np.load(zl / "z_M01u.npy", mmap_mode="r")
    frame["burden_excl_depth_0_2"] = burden_from_array(np.asarray(z), list(range(3, 21)))
    counts = {"G": frame.loc[frame.cohort_G].diagnosis_at_scan.value_counts().to_dict(),
              "C": frame.loc[frame.cohort_C].diagnosis_at_scan.value_counts().to_dict(),
              "C_missing_cognition": int((frame.cohort_C & frame.global_cognition.isna()).sum())}
    if not smoke and (counts["G"] != {"Normal": 156, "MCI": 15, "AD": 6} or counts["C_missing_cognition"]):
        raise RuntimeError(f"Cohorts differ from R7 §3 counts: {counts}")
    rng = np.random.default_rng(SEED)

    primary = all_tests(frame, "burden")
    p = [primary[t]["p_value"] for t in ("P1a", "P1b", "P2")]
    for t, ph in zip(("P1a", "P1b", "P2"), multipletests(p, method="holm")[1]):
        primary[t]["p_holm"] = float(ph)
    pd.DataFrame(flatten(primary, "primary")).to_csv(out / "primary_results.csv", index=False)
    median_difference(frame, "burden", rng).to_csv(out / "primary_median_differences.csv", index=False)

    rows = flatten(all_tests(frame, "outer_positive"), "secondary: outer positive burden (Z > 2, depths 0-6)")
    pd.DataFrame(rows).to_csv(out / "secondary_results.csv", index=False)
    median_difference(frame, "outer_positive", rng).to_csv(out / "secondary_median_differences.csv", index=False)

    sens = []
    sens += flatten(all_tests(frame, "burden_empirical"), "S1 empirical thresholds (-1.986, 2.070)")
    sens += flatten(cognition_test(frame, "burden", adjust_dx=True), "S2 cognition model + diagnosis")
    sens += flatten(cognition_test(frame, "burden", cohort="cohort_G"), "S3 cognition in CN/MCI/AD only")
    cov98 = frame.loc[frame.coverage_ge_0_98]
    sens += flatten(all_tests(cov98, "burden"), "S4 coverage >= 98%")
    sens += flatten(all_tests(frame, "burden_nonref_3mm"), "S5 non-reference scored at 3 mm")
    if "burden_m01" in frame:
        sens += flatten(all_tests(frame, "burden_m01"), "S6 M01-type Z layer (intercept pooled)")
    sens += flatten(all_tests(frame, "burden_excl_depth_0_2"), "S7 excluding depths 0-2")
    sens += flatten(all_tests(frame, "burden", " + protocol_p2"), "A3b protocol covariate (P2 vs other)")
    excl = frame.loc[~frame.subject_id.isin(["D0029", "D0267"])]
    sens += flatten(all_tests(excl, "burden"), "A3c excluding D0029, D0267")
    sens_df = pd.DataFrame(sens)
    for k in ("estimate", "ci_low", "ci_high"):
        sens_df[k + "_pp"] = np.where(sens_df.test.isin(["P1a", "P1b"]), 100 * sens_df[k], np.nan)
    sens_df.to_csv(out / "sensitivity_results.csv", index=False)

    balance = frame.loc[frame.cohort_C].assign(sex=lambda d: d.SUBJECT_SEX.map(SEX_LABEL)).groupby(
        "diagnosis_at_scan").agg(n=("subject_id", "size"), age_mean=("age_at_scan", "mean"),
                                 age_min=("age_at_scan", "min"), age_max=("age_at_scan", "max"),
                                 male=("sex", lambda s: int((s == "male").sum())),
                                 female=("sex", lambda s: int((s == "female").sum())),
                                 coverage_mean=("coverage_fraction", "mean"),
                                 protocol_p2=("protocol_p2", "sum"),
                                 cognition_mean=("global_cognition", "mean"))
    balance.to_csv(out / "cohort_characteristics.csv")
    examples = select_examples(frame)
    examples[["rule", "subject_id", "diagnosis_at_scan", "age_at_scan", "global_cognition"]].to_csv(
        out / "fig7a_examples.csv", index=False)
    frame.to_csv(out / "participant_table.csv", index=False)
    if not smoke:
        figures(out, np.asarray(z), frame, pd.read_csv(zl / "positions.csv"), examples)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)), "counts": counts,
        "inputs": [str(p) for p in (zl, flow_path, protocol_path, m01)],
        "s6_available": "burden_m01" in frame, "d0236_note":
            "Excluding D0236 from the young reference changes only the T layer; R7 analyses use the Z layer "
            "(older-CN reference), so their results are unaffected by construction.",
        "coverage_covariate": "coverage_fraction", "bootstrap_draws": DRAWS, "seed": SEED,
        "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
