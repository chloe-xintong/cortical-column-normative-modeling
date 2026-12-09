"""Audit frozen inputs and export the original Figure 3 PCA basis."""
import argparse
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure3.computation.figure3_statistics import weighted_pca
from analysis_results.figure6_new import run_young_reference as base


def loadings(means, moments):
    _, _, vectors, _, _ = weighted_pca(means, moments)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(21), atol=1e-8)
    np.testing.assert_allclose(vectors[:, :3].sum(axis=0), 0, atol=1e-8)
    return vectors


def cohort_table(flow, order, roster):
    young, targets, _ = base.build_rosters(flow, order, roster)
    rows = []

    def filter_rows(group, frame, keep, rule):
        selected = frame.loc[keep]
        rows.append((group, rule, len(frame), len(frame) - len(selected), len(selected)))
        return selected

    for group, low, high, expected in (
        ("young_cn_reference", 0, 50, young), ("older_cn_target", 50, 79, targets)
    ):
        cn = filter_rows(group, flow, flow.diagnosis_at_scan.eq("Normal"), "CN diagnosis")
        cn = filter_rows(group, cn, cn.age_at_scan.ge(low) & (
            cn.age_at_scan.lt(high) if high == 50 else cn.age_at_scan.le(78)
        ), "age <50" if high == 50 else "age 50–78 inclusive")
        cn = filter_rows(group, cn, ~cn.subject_id.isin(base.SOURCE_IMAGE_EXCLUSIONS),
                         "source image QC: D0271/D0285")
        cn = filter_rows(group, cn, cn.figure5_primary_eligible & cn.subject_id.isin(order.subject_id),
                         "Figure 5 primary eligibility and source matrix membership")
        cn = filter_rows(group, cn, cn.SUBJECT_SEX.isin([1, 2]), "valid sex code")
        assert set(cn.subject_id) == set(expected.loc[expected.model_role.eq(group), "subject_id"])

    for dx, retained in (("MCI", base.RETAINED_MCI_PRE_AGE), ("AD", base.RETAINED_AD_PRE_AGE)):
        clinical = filter_rows(dx, flow, flow.diagnosis_at_scan.eq(dx), "diagnosis")
        clinical = filter_rows(dx, clinical, ~clinical.subject_id.isin(base.SOURCE_IMAGE_EXCLUSIONS),
                               "source image QC: D0271/D0285")
        clinical = filter_rows(dx, clinical, clinical.subject_id.ne("D0142"), "exclude D0142")
        clinical = filter_rows(dx, clinical, clinical.subject_id.isin(retained), "frozen clinical allowlist")
        clinical = filter_rows(dx, clinical, clinical.age_at_scan.between(41, 78), "age support 41–78")
        clinical = filter_rows(dx, clinical, clinical.subject_id.isin(roster.subject_id), "Figure 7 roster")
        assert set(clinical.subject_id) == set(targets.loc[targets.diagnosis_at_scan.eq(dx), "subject_id"])
    assert "D0156" in set(targets.subject_id)
    return pd.DataFrame(rows, columns=["cohort", "rule", "before", "excluded", "after"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    started = time.time()
    root = base.REPO / "analysis_results/figure6_modeling/outputs"
    out = root / ("task0" if args.mode == "full" else "task0_smoke")
    feature = base.FEATURE_ROOT
    fig7 = base.FIGURE7_ROOT / "inputs"
    paths = {
        "MD": feature / "matrices/X_ico4_md.npy",
        "Thickness": base.FIGURE6_ROOT / "inputs/X_ico4_local_freesurfer_thickness.npy",
        "Subject order": feature / "subject_order.csv",
        "Final roster": fig7 / "final_analysis_roster.csv",
        "Cohort flow": fig7 / "cohort_flow_coverage95_n313.csv",
        "Spatial edges": base.REPO / (
            "analysis_results/figure6/\u786e\u5b9a\u6270\u52a8\u56e0\u7d20/distance/"
            "column_age_prediction_Figure5_CN196/age_prediction/features/ico4_weight_graph_edges.npz"
        ),
        "Fig 3 statistics": feature.parents[2] / (
            "figure3_depth_thickness_coverage95/cache/subject_sufficient_statistics.npz"
        ),
    }
    for hemi in ("lh", "rh"):
        paths[f"{hemi} white surface"] = Path(f"/home/apps/freesurfer/subjects/fsaverage4/surf/{hemi}.white")
    base.require_files(list(paths.values()))
    flow, order, roster = (pd.read_csv(paths[key]) for key in ("Cohort flow", "Subject order", "Final roster"))
    cohort = cohort_table(flow, order, roster)
    with np.load(paths["Fig 3 statistics"], allow_pickle=False) as cache:
        means, moments = cache["means"], cache["moments"]
        assert means.shape == (313, 21) and moments.shape == (313, 21, 21)
        count = 4 if args.mode == "smoke" else len(means)
        vectors = loadings(means[:count], moments[:count])
    out.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(out / "cohort_table.csv", index=False)
    np.save(out / "fig3_pca_loadings.npy", vectors, allow_pickle=False)
    lines = ["# Task 0 input paths", "", "| Input | Verified path |", "| --- | --- |"]
    lines.extend(f"| {name} | `{path}` |" for name, path in paths.items())
    lines.extend(["", "The frozen Figure 6 input root lives in the external result tree.",
                  "The warped delta module imports from analysis_results.figure6_new.",
                  f"PCA uses equal subject weights and {count} cached subjects."])
    (out / "path_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "inputs": {name: {"path": str(path), "sha256": base.sha256(path)} for name, path in paths.items()},
        "parameters": {"mode": args.mode, "pca_subjects": count},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "started_utc_epoch": started,
        "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
