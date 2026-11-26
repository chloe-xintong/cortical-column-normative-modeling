"""Pre-Figure 7 check 1: DWI acquisition-protocol inventory (no outcome is read).

Participants: R7 cohort C plus the 37 young CN reference. Sources: raw DWI JSON
sidecars, bval/bvec files and NIfTI headers listed in the harmonized ADRC
data inventory. A protocol is a unique combination of the acquisition fields
below (ProtocolName/SeriesDescription labels are reported but not used).
"""
import json
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
INVENTORY = base.REPO / "data_preparation/data_inventory/adrc_data_inventory_harmonized.csv"
SIGNATURE = ["ManufacturersModelName", "SoftwareVersions", "MagneticFieldStrength", "b_values", "n_directions",
             "n_b0", "voxel_mm", "matrix", "AcquisitionMatrixPE", "ReconMatrixPE", "PartialFourier",
             "EffectiveEchoSpacing", "TotalReadoutTime", "EchoTime", "RepetitionTime",
             "MultibandAccelerationFactor", "PhaseEncodingDirection"]
LABELS = ["ProtocolName", "SeriesDescription", "StationName"]


def age_group(age, young):
    if young:
        return "young CN <50"
    return "50-59" if age < 60 else ("60-69" if age < 70 else "70-78")


def describe(row):
    meta = json.loads(Path(row.dwi_json_path).read_text())
    bval = np.loadtxt(row.bval_path).ravel()
    image = nib.load(row.dwi_path)
    zooms = image.header.get_zooms()[:3]
    shells = sorted({int(round(b / 50) * 50) for b in bval})
    out = {k: meta.get(k) for k in [*SIGNATURE, *LABELS] if k not in
           ("b_values", "n_directions", "n_b0", "voxel_mm", "matrix")}
    out.update({
        "b_values": ";".join(map(str, shells)), "n_directions": int((bval > 50).sum()),
        "n_b0": int((bval <= 50).sum()), "voxel_mm": "x".join(f"{z:.3f}" for z in zooms),
        "matrix": "x".join(map(str, image.shape[:3])), "PatientSex_dicom": meta.get("PatientSex"),
        "dwi_json": row.dwi_json_path,
    })
    return out


def main():
    started = time.time()
    membership = pd.read_csv(ROOT / "r7_cohort/cohort_membership.csv", dtype={"subject_id": str})
    young, *_ = warped_delta.inputs()
    people = pd.concat([
        membership.loc[membership.cohort_C, ["subject_id", "diagnosis_at_scan", "age_at_scan", "SUBJECT_SEX"]]
        .assign(young=False),
        young[["subject_id", "diagnosis_at_scan", "actual_age", "SUBJECT_SEX"]]
        .rename(columns={"actual_age": "age_at_scan"}).assign(young=True),
    ], ignore_index=True)
    if people.subject_id.duplicated().any() or len(people) != 217 + 37:
        raise ValueError("Unexpected participant set")
    inventory = pd.read_csv(INVENTORY, dtype={"subject": str}).set_index("subject")
    missing = sorted(set(people.subject_id) - set(inventory.index))
    if missing:
        raise ValueError(f"Participants missing from the raw inventory: {missing}")
    rows = [describe(inventory.loc[s]) for s in people.subject_id]
    table = pd.concat([people.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    table["age_group"] = [age_group(a, y) for a, y in zip(table.age_at_scan, table.young)]
    keys = table[SIGNATURE].astype(str).agg(" | ".join, axis=1)
    codes = {k: f"P{i + 1}" for i, k in enumerate(keys.value_counts().index)}
    table["protocol"] = keys.map(codes)
    out = ROOT / "pre_fig7_checks"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "dwi_protocol_by_participant.csv", index=False)
    protocols = (table.groupby("protocol")[SIGNATURE].first()
                 .join(table.groupby("protocol").size().rename("n_participants"))
                 .join(table.groupby("protocol")[LABELS[0]].agg(lambda v: ";".join(sorted(set(map(str, v)))))
                       .rename("protocol_names")))
    protocols.sort_values("n_participants", ascending=False).to_csv(out / "dwi_protocols.csv")
    varying = [c for c in SIGNATURE if table[c].astype(str).nunique() > 1]
    group = np.where(table.young, "Young CN", table.diagnosis_at_scan)
    pd.crosstab([group, table.age_group], table.protocol, margins=True).to_csv(out / "protocol_by_diagnosis_age.csv")
    for field in varying:
        pd.crosstab([group, table.age_group], table[field].astype(str), margins=True).to_csv(
            out / f"field_{field}_by_diagnosis_age.csv")
    base.write_json(out / "protocol_summary.json", {
        "n_participants": len(table), "n_protocols": len(codes), "varying_fields": varying,
        "constant_fields": {c: str(table[c].iloc[0]) for c in SIGNATURE if c not in varying},
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)), "inventory": str(INVENTORY),
        "reads_outcomes": False, "elapsed_seconds": time.time() - started,
    })
    print(json.dumps({"n_protocols": len(codes), "varying": varying}, indent=1))


if __name__ == "__main__":
    main()
