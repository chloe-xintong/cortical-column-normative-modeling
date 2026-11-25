"""Figure 7 smoke test for Task 6 outputs (format and flow only).

1. Column check: the Task 6 burden tables must contain every column of the frozen
   Figure 7 burden tables.
2. Flow check: run the unmodified Figure 7 entry points on the Task 6 tables in a
   temporary directory. Their outputs (if any) are deleted unread; only the exit
   status and the last line of stderr are recorded. No group or cognition result
   is read or reported.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from analysis_results.figure6_new import run_young_reference as base

FIG7 = base.REPO / "analysis_results/figure7"
TASK6 = base.REPO / "analysis_results/figure6_modeling/outputs/task6"


def main():
    z = TASK6 / "z_layer"
    total, band = z / "participant_deviation_burden.csv", z / "participant_depth_band_deviation_burden.csv"
    report = {"columns": {}, "scripts": {}}
    for ours, frozen in ((total, FIG7 / "outputs/participant_deviation_burden.csv"),
                         (band, FIG7 / "outputs/participant_depth_band_deviation_burden.csv")):
        missing = sorted(set(pd.read_csv(frozen, nrows=0).columns) - set(pd.read_csv(ours, nrows=0).columns))
        report["columns"][ours.name] = {"missing_frozen_columns": missing, "pass": not missing,
                                        "rows": int(len(pd.read_csv(ours, usecols=["subject_id"])))}
    commands = {
        "analyze_figure7.py": ["--burden", str(total)],
        "analyze_figure7b_depth_bands.py": ["--total-burden", str(total), "--band-burden", str(band)],
    }
    for script, args in commands.items():
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, str(FIG7 / "scripts" / script), *args, "--output-dir", tmp],
                                 capture_output=True, text=True, cwd=base.REPO)
            report["scripts"][script] = {
                "returncode": run.returncode, "pass": run.returncode == 0,
                "last_stderr_line": (run.stderr.strip().splitlines() or [""])[-1],
                "outputs_discarded_unread": True,
            }
    report["pass"] = all(v["pass"] for v in (*report["columns"].values(), *report["scripts"].values()))
    (TASK6 / "fig7_smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
