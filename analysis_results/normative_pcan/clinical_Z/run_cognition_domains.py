"""Exploratory R7-B associations for the five GCC component domains."""
import hashlib
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from analysis_results.figure6_new import run_young_reference as base

OUT = Path(__file__).resolve().parent
SOURCE = Path("/mnt/newStor/paros/paros_WORK/xintong/data/ADRC_harmonized_metadata_QIAL_imaging_matches.csv")
DOMAINS = ["Memory", "Executive_Function", "Processing_Speed", "Language", "Visuospatial"]
FORMULA = "outcome ~ burden_z + age_at_scan + C(SUBJECT_SEX) + coverage_fraction"


def main():
    cohort = sys.argv[1] if len(sys.argv) > 1 else "C"   # G: user decision 2026-12-08
    suffix = "" if cohort == "C" else f"_{cohort}"
    f = pd.read_csv(OUT / "participant_table.csv", dtype={"subject_id": str})
    flow = pd.read_csv(base.FIGURE7_ROOT / "inputs/cohort_flow_coverage95_n313.csv",
                       dtype={"subject_id": str, "PTID_clean": str, "VISITNUM": str})
    q = pd.read_csv(SOURCE, low_memory=False, dtype={"PTID_clean": str, "VISITNUM": str})
    if q.duplicated(["PTID_clean", "VISITNUM"]).any():
        raise RuntimeError("QIAL visit key is not unique")
    keys = flow.set_index("subject_id").loc[f.subject_id, ["PTID_clean", "VISITNUM"]].reset_index(drop=True)
    f = pd.concat([f.reset_index(drop=True), keys], axis=1)
    cols = ["PTID_clean", "VISITNUM", "Global_Cognition_Composite"]
    for domain in DOMAINS:
        cols += [domain + "_Composite", domain + "_Composite_n_components",
                 domain + "_Composite_source_columns"]
    f = f.merge(q[cols], on=["PTID_clean", "VISITNUM"], how="left", validate="many_to_one")
    if len(f) != 217 or f["Global_Cognition_Composite"].isna().any():
        raise RuntimeError("Incomplete matched-visit cognition merge")
    if not np.allclose(f.global_cognition, f.Global_Cognition_Composite, atol=0, rtol=0):
        raise RuntimeError("Matched-visit GCC differs from original cohort")
    rows = []
    for domain in DOMAINS:
        col = domain + "_Composite"
        d = f.loc[f[f"cohort_{cohort}"] & f[col].notna()].copy()
        if d[col].nunique() < 3:
            raise RuntimeError(f"Insufficient outcome variation: {domain}")
        d["outcome"] = d[col]
        d["burden_z"] = (d.burden - d.burden.mean()) / d.burden.std(ddof=0)
        sd = d.outcome.std(ddof=0)
        for variant, formula in (("R7-B covariates", FORMULA),
                                 ("plus diagnosis sensitivity", FORMULA + " + C(diagnosis_at_scan)")):
            fit = smf.ols(formula, data=d).fit(cov_type="HC3")
            lo, hi = fit.conf_int().loc["burden_z"]
            rows.append({"domain": domain, "model": variant,
                "source_tests": ";".join(sorted(set(d[domain + "_Composite_source_columns"].dropna().astype(str)))),
                "n": len(d), "missing_from_cohort": int(f[f"cohort_{cohort}"].sum()) - len(d), "burden_sd": d.burden.std(ddof=0),
                "outcome_sd": sd, "beta_per_burden_sd": fit.params["burden_z"],
                "ci_low": lo, "ci_high": hi,
                "standardized_beta": fit.params["burden_z"] / sd,
                "standardized_ci_low": lo / sd, "standardized_ci_high": hi / sd})
    pd.DataFrame(rows).to_csv(OUT / f"cognition_domain_results{suffix}.csv", index=False)
    (OUT / f"cognition_domain_metadata{suffix}.json").write_text(json.dumps({
        "source": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "cohort": f"R7-B {cohort}, matched QIAL visit", "n": int(f[f"cohort_{cohort}"].sum()),
        "model": FORMULA, "covariance": "HC3", "interpretation": "exploratory, CI only, no p values",
        "gcc_verified_identical": True}, indent=2))


if __name__ == "__main__":
    main()
