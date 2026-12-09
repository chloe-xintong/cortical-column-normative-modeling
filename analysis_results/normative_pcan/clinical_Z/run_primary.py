"""R7-B PCA-N/Z2 scores and prespecified primary family."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from analysis_results.figure6_modeling import fig7_r7, pca_n, task4, task6, v4z
from analysis_results.figure6_new import run_young_reference as base

OUT = Path(__file__).resolve().parent


def design(age, sex, thick, knots):
    age = np.asarray(age)
    sex = np.asarray(sex)
    n, nodes = thick.shape
    fixed = np.column_stack([np.ones(n), v4z.natural_spline(age, knots), (sex == 2).astype(float)])
    return np.concatenate([np.broadcast_to(fixed[:, None, :], (n, nodes, 4)), thick[..., None]], axis=-1)


def main():
    ref = v4z.cohort(False)
    target = task6.load(False, r7=True)
    roster = pd.read_csv(base.REPO / "analysis_results/figure6_modeling/outputs/r7_cohort/cohort_membership.csv")
    roster = roster.loc[roster.cohort_C].copy()
    target_rows = target["targets"].set_index("subject_id").loc[roster.subject_id]
    cn_ref = set(ref["ids"][ref["older"]])
    cn_g = set(roster.loc[roster.diagnosis_at_scan.eq("Normal"), "subject_id"])
    if cn_ref != cn_g or len(roster) != 217:
        raise RuntimeError("R7-B reference/cohort ID mismatch")
    ly = task4.transform_profiles(ref["y"], "log")
    mu = pca_n.node_mean(ly[~ref["older"]])
    P, _ = pca_n.pca_basis(ly[~ref["older"]] - mu)
    if not P[:7, 1].mean() < P[14:, 1].mean():
        raise RuntimeError("PC2 frozen orientation mismatch")
    P[:, 1] *= -1
    scores = ly @ P
    knots = v4z.spline_knots(ref["age"])
    folds = v4z.folds(ref["age"])
    z = np.full((len(roster), ly.shape[1], 3), np.nan, dtype=np.float32)
    id_pos = {sid: i for i, sid in enumerate(roster.subject_id)}
    for fold in range(5):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero((folds == fold) & ref["older"])
        model = v4z.fit_candidate(scores[train], v4z.design(ref, train, "Z2", knots),
                                   ref["age"][train], ref["weights"], hetero=True, scale="raw")
        pred, _ = v4z.predict(model, scores[test], v4z.design(ref, test, "Z2", knots),
                              ref["age"][test], scale="raw")
        for j, r in enumerate(test):
            z[id_pos[ref["ids"][r]]] = pred[j]
        print(f"OOF fold {fold+1}/5", flush=True)
    train = np.arange(len(ref["ids"]))
    model = v4z.fit_candidate(scores, v4z.design(ref, train, "Z2", knots),
                               ref["age"], ref["weights"], hetero=True, scale="raw")
    nonref = np.flatnonzero(~roster.diagnosis_at_scan.eq("Normal").to_numpy())
    ids = roster.subject_id.iloc[nonref]
    rows = target_rows.loc[ids]
    matrix_rows = target["targets"].set_index("subject_id").index.get_indexer(ids)
    y = task4.transform_profiles(target["y"][matrix_rows], "log") @ P
    thick = target["x_z"][matrix_rows, :, 3]
    pred, _ = v4z.predict(model, y, design(rows.actual_age.to_numpy(float),
                                            rows.SUBJECT_SEX.to_numpy(float), thick, knots),
                              rows.actual_age.to_numpy(float), scale="raw")
    z[nonref] = pred
    np.save(OUT / "z2_pcan.npy", z)
    valid = np.isfinite(z)
    burden = np.sum(valid & (np.abs(z) > 2), axis=(1, 2)) / np.sum(valid, axis=(1, 2))
    pc2_positive = np.sum(valid[:, :, 1] & (z[:, :, 1] > 2), axis=1) / np.sum(valid[:, :, 1], axis=1)
    frame = roster[["subject_id", "diagnosis_at_scan", "age_at_scan", "SUBJECT_SEX", "cohort_G", "cohort_C"]].copy()
    flow = pd.read_csv(base.FIGURE7_ROOT / "inputs/cohort_flow_coverage95_n313.csv").set_index("subject_id")
    frame["coverage_fraction"] = frame.subject_id.map(flow.coverage_fraction)
    frame["global_cognition"] = frame.subject_id.map(flow.Global_Cognition_Composite)
    frame["burden"] = burden
    frame["pc2_positive"] = pc2_positive
    frame.to_csv(OUT / "participant_table.csv", index=False)
    result = fig7_r7.all_tests(frame, "burden")
    for test, p in zip(("P1a", "P1b", "P2"), multipletests([result[t]["p_value"] for t in ("P1a", "P1b", "P2")], method="holm")[1]):
        result[test]["p_holm"] = p
    pd.DataFrame(fig7_r7.flatten(result, "primary")).to_csv(OUT / "primary_results.csv", index=False)
    fig7_r7.median_difference(frame, "burden", np.random.default_rng(20261203)).to_csv(
        OUT / "primary_median_differences.csv", index=False)
    pd.DataFrame(fig7_r7.flatten(fig7_r7.all_tests(frame, "pc2_positive"), "secondary PC2 positive")).drop(columns=["p_value"]).to_csv(
        OUT / "secondary_pc2_positive.csv", index=False)
    (OUT / "run_metadata.json").write_text(json.dumps({"preregistration_commit": "6777b20", "n_reference": 193,
          "n_young": 37, "n_older_cn": 156, "n_G": 177, "n_C": 217, "pc2_flipped": True,
          "scope": "primary family and PC2 positive secondary only"}, indent=2))


if __name__ == "__main__":
    main()
