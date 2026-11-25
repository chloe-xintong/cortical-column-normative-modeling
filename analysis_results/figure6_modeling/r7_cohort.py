"""R7 §3 analysis cohorts G and C: participant lists and step-by-step exclusion counts.

No deviation score, burden or outcome is read. Source: the formal N = 313
coverage-≥95% cohort flow.
"""
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
AGE_MIN, AGE_MAX = 50.0, 78.0
FROZEN_EXCLUSIONS = {"D0142": "existing frozen downstream rule (Figure 6 patient roster)"}
DIAGNOSES = ["Normal", "MCI", "AD", "Other/Impaired non-demented", "Unknown"]


def build(flow, older_cn_ids, figure7_ids):
    """Apply R7 §3 steps in order; return (cohort frame, step table)."""
    frame = flow.copy()
    frame["excluded_at"] = ""
    steps = []

    def record(name, keep, reason):
        drop = frame.excluded_at.eq("") & ~keep
        frame.loc[drop, "excluded_at"] = reason
        remaining = frame.excluded_at.eq("")
        row = {"step": name, "reason": reason, "excluded_n": int(drop.sum()),
               "remaining_n": int(remaining.sum())}
        for dx in DIAGNOSES:
            row[f"excluded_{dx}"] = int((drop & frame.diagnosis_at_scan.eq(dx)).sum())
            row[f"remaining_{dx}"] = int((remaining & frame.diagnosis_at_scan.eq(dx)).sum())
        steps.append(row)

    record("0 start", np.ones(len(frame), bool), "formal coverage ≥ 95% cohort (N = 313)")
    record("1 coverage", frame.passes_minimum_coverage.astype(bool), "coverage < 95%")
    record("2 registration QC", frame.option3_qc_pass.astype(bool) & ~frame.manual_registration_qc_excluded.astype(bool),
           "registration QC failed")
    record("3 source-image QC", ~frame.subject_id.isin(base.SOURCE_IMAGE_EXCLUSIONS), "D0271/D0285 source-image exclusion")
    record("4 frozen rule", ~frame.subject_id.isin(FROZEN_EXCLUSIONS), "D0142 existing frozen downstream exclusion")
    record("5 sex code", frame.SUBJECT_SEX.isin([1, 2]), "sex code not 1/2")
    record("6 age 50-78", frame.age_at_scan.between(AGE_MIN, AGE_MAX, inclusive="both"),
           "age outside 50-78 (Z-layer reference range)")
    normal = frame.diagnosis_at_scan.eq("Normal")
    record("7 Normal = Z-layer older CN", ~normal | frame.subject_id.isin(older_cn_ids),
           "Normal but not one of the 156 Z-layer older CN (Figure 5/6 primary eligibility)")
    record("8 MD/thickness arrays", normal | frame.subject_id.isin(figure7_ids),
           "non-Normal without Figure 7 MD/thickness rows")
    kept = frame.excluded_at.eq("")
    frame["cohort_G"] = kept & frame.diagnosis_at_scan.isin(["Normal", "MCI", "AD"])
    has_cognition = frame.Global_Cognition_Composite.notna()
    frame["cohort_C"] = kept & has_cognition
    steps.append({"step": "G", "reason": "Normal (156 OOF) + MCI + AD", "excluded_n": np.nan,
                  "remaining_n": int(frame.cohort_G.sum()),
                  **{f"remaining_{dx}": int((frame.cohort_G & frame.diagnosis_at_scan.eq(dx)).sum())
                     for dx in DIAGNOSES}})
    no_cog = kept & ~has_cognition
    steps.append({"step": "C", "reason": "all kept with Global Cognition Composite",
                  "excluded_n": int(no_cog.sum()), "remaining_n": int(frame.cohort_C.sum()),
                  **{f"excluded_{dx}": int((no_cog & frame.diagnosis_at_scan.eq(dx)).sum()) for dx in DIAGNOSES},
                  **{f"remaining_{dx}": int((frame.cohort_C & frame.diagnosis_at_scan.eq(dx)).sum())
                     for dx in DIAGNOSES}})
    return frame, pd.DataFrame(steps)


def main():
    started = time.time()
    flow_path = base.FIGURE7_ROOT / "inputs/cohort_flow_coverage95_n313.csv"
    roster_path = base.FIGURE7_ROOT / "inputs/final_analysis_roster.csv"
    flow = pd.read_csv(flow_path, dtype={"subject_id": str})
    if len(flow) != 313:
        raise ValueError("Expected the N = 313 cohort flow")
    figure7 = pd.read_csv(roster_path, dtype={"subject_id": str})
    _, targets, *_ = warped_delta.inputs()
    older_cn = set(targets.loc[targets.diagnosis_at_scan.eq("Normal"), "subject_id"])
    if len(older_cn) != 156:
        raise ValueError("Expected 156 Z-layer older CN")
    frame, steps = build(flow, older_cn, set(figure7.subject_id))
    out = ROOT / "r7_cohort"
    out.mkdir(parents=True, exist_ok=True)
    steps.to_csv(out / "cohort_steps.csv", index=False)
    cols = ["subject_id", "diagnosis_at_scan", "age_at_scan", "SUBJECT_SEX", "excluded_at", "cohort_G", "cohort_C"]
    frame[cols].to_csv(out / "cohort_membership.csv", index=False)
    summary = pd.DataFrame({
        "G": frame.loc[frame.cohort_G].diagnosis_at_scan.value_counts(),
        "C": frame.loc[frame.cohort_C].diagnosis_at_scan.value_counts(),
    }).reindex(DIAGNOSES).fillna(0).astype(int)
    summary.loc["total"] = summary.sum()
    summary.to_csv(out / "cohort_counts.csv")
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in (flow_path, roster_path)],
        "parameters": {"age_range": [AGE_MIN, AGE_MAX], "frozen_exclusions": FROZEN_EXCLUSIONS,
                       "rule": "R7 §3", "reads_outcomes": False},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })
    print(summary.to_string())
    print(steps.drop(columns=[c for c in steps if c.startswith("remaining_")]).to_string(index=False))


if __name__ == "__main__":
    main()
