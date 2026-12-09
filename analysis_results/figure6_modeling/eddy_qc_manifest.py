"""Manifest for the eddy-QC rerun (cohort C plus the 37 young CN; QC only).

The original arguments are read from each participant's preprocessed MIF
command history (raw DWI, bvec, bval, -pe_dir, -readout_time, eddy options);
the reverse-phase b0 comes from the harmonized raw-data inventory. Nothing in
the existing processing is modified.
"""
import re
import shlex
import subprocess
from pathlib import Path

import pandas as pd

from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
PROCESSED = Path("/mnt/newStor/paros/paros_WORK/xintong/data/processed/dwi")
INVENTORY = base.REPO / "data_preparation/data_inventory/adrc_data_inventory_harmonized.csv"
OUT_ROOT = Path("/mnt/newStor/paros/paros_WORK/xintong/results/qc/eddy_qc_rerun")


def parse_history(subject):
    mif = PROCESSED / subject / f"{subject}_04_preprocessed.mif"
    history = subprocess.run(["mrinfo", str(mif), "-property", "command_history"],
                             capture_output=True, text=True, check=True).stdout.splitlines()
    convert = next(h for h in history if h.startswith("mrconvert "))
    preproc = next(h for h in history if "dwifslpreproc" in h.split()[0])
    c = shlex.split(re.sub(r"\s+\(version=[^)]*\)\s*$", "", convert))
    p = shlex.split(re.sub(r"\s+\(version=[^)]*\)\s*$", "", preproc))
    grad = c.index("-fslgrad")
    return {"subject_id": subject, "dwi": c[1], "bvec": c[grad + 1], "bval": c[grad + 2],
            "pe_dir": p[p.index("-pe_dir") + 1], "readout_time": p[p.index("-readout_time") + 1],
            "eddy_options": p[p.index("-eddy_options") + 1].strip(), "rpe_pair": "-rpe_pair" in p,
            "source_mif": str(mif)}


def main():
    protocol = pd.read_csv(ROOT / "pre_fig7_checks/dwi_protocol_by_participant.csv", dtype={"subject_id": str})
    inventory = pd.read_csv(INVENTORY, dtype={"subject": str}).set_index("subject")
    rows = []
    for subject in protocol.subject_id:
        row = parse_history(subject)
        row["reverse_b0"] = inventory.loc[subject, "reverse_b0_path"]
        for key, col in (("dwi", "dwi_path"), ("bvec", "bvec_path"), ("bval", "bval_path")):
            history, canonical = row[key], inventory.loc[subject, col]
            row[f"history_{key}"] = history
            if Path(history).name != Path(canonical).name:
                raise ValueError(f"{subject}: history {key} {history} is not {canonical}")
            if history != canonical and Path(history).is_file() and \
                    base.sha256(Path(history)) != base.sha256(Path(canonical)):
                raise ValueError(f"{subject}: history {key} copy differs in content")
            row[key] = canonical
        if row["eddy_options"] != "--repol --slm=linear" or not row["rpe_pair"]:
            raise ValueError(f"{subject}: unexpected original options {row['eddy_options']!r}")
        for key in ("dwi", "bvec", "bval", "reverse_b0"):
            if not Path(row[key]).is_file():
                raise FileNotFoundError(f"{subject}: {key} {row[key]}")
        row["output_dir"] = str(OUT_ROOT / subject)
        rows.append(row)
    manifest = pd.DataFrame(rows)
    out = ROOT / "pre_fig7_checks"
    manifest.to_csv(out / "eddy_qc_rerun_manifest.csv", index=False)
    print(manifest.pe_dir.value_counts().to_dict(), manifest.readout_time.value_counts().to_dict(), len(manifest))


if __name__ == "__main__":
    main()
