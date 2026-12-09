"""Figure 7 smoke test for Task 6 outputs (format and flow only).

1. Column check: the Task 6 burden tables must contain every column of the frozen
   Figure 7 burden tables.
2. Flow check: run the Figure 7 entry points on the Task 6 tables in a temporary
   directory. Without --r7 they use their frozen cohort checks; with --r7 the
   configurable checks are set to the R7 cohorts (G: N = 177; C: N = 217). Their outputs (if any) are deleted unread; only the exit
   status and the last line of stderr are recorded. No group or cognition result
   is read or reported.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from analysis_results.figure6_new import run_young_reference as base

FIG7 = base.REPO / "analysis_results/figure7"
OUTPUTS = base.REPO / "analysis_results/figure6_modeling/outputs"
# R7 §3 cohorts: G for group comparison (Fig 7A script), C for cognition (Fig 7B script).
R7_ARGS = {
    "analyze_figure7.py": ["--cohort-column", "cohort_G", "--expected-n", "177",
                           "--normal-role", "older_cn_target"],
    "analyze_figure7b_depth_bands.py": ["--cohort-column", "cohort_C", "--expected-n", "217",
                                        "--expected-cognition-n", "217"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r7", action="store_true", help="R7 cohort tables and configured cohort checks")
    r7 = parser.parse_args().r7
    TASK6 = OUTPUTS / ("task6_r7" if r7 else "task6")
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
        args = args + (R7_ARGS[script] if r7 else [])
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, str(FIG7 / "scripts" / script), *args, "--output-dir", tmp],
                                 capture_output=True, text=True, cwd=base.REPO)
            report["scripts"][script] = {
                "returncode": run.returncode, "pass": run.returncode == 0,
                "last_stderr_line": (run.stderr.strip().splitlines() or [""])[-1],
                "outputs_discarded_unread": True,
            }
    report["r7"] = r7
    report["pass"] = all(v["pass"] for v in (*report["columns"].values(), *report["scripts"].values()))
    (TASK6 / "fig7_smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
