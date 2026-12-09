"""Exploratory matched-visit clinical associations with frozen Z2 node burden."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent / "clinical_indicators"
ROOT = Path("/mnt/newStor/paros/paros_WORK/xintong")
COHORT = Path(__file__).resolve().parent / "participant_table.csv"
FLOW = ROOT / "result/cortical_trajectory_analysis/analysis_results/figure7/inputs/cohort_flow_coverage95_n313.csv"
CLINICAL = ROOT / "data/ADRC_harmonized_metadata_QIAL_imaging_matches.csv"


def main():
    OUT.mkdir(exist_ok=True)
    p = pd.read_csv(COHORT, dtype={"subject_id": str})
    p = p.loc[p.age_at_scan.between(28, 78)].copy()
    f = pd.read_csv(FLOW, dtype={"subject_id": str, "PTID_clean": str, "VISITNUM": str})
    q = pd.read_csv(CLINICAL, dtype={"PTID_clean": str, "VISITNUM": str}, low_memory=False)
    assert not f.subject_id.duplicated().any() and not q.duplicated(["PTID_clean", "VISITNUM"]).any()
    d = p.merge(f[["subject_id", "PTID_clean", "VISITNUM"]], on="subject_id", validate="one_to_one")
    d = d.merge(q, on=["PTID_clean", "VISITNUM"], validate="one_to_one")
    assert len(d) == len(p) == 217
    d["burden"] = pd.to_numeric(d.burden, errors="coerce")
    d["AB42_AB40"] = pd.to_numeric(d.AB42, errors="coerce") / pd.to_numeric(d.AB40, errors="coerce")
    specs = [
        ("APOE ε4 carriage", "APOE4_carriage", "risk_CN", "binary"),
        ("Systolic BP", "BPSYS_AVG", "risk_CN", "continuous"),
        ("Diastolic BP", "BPDIA_AVG", "risk_CN", "continuous"),
        ("Diabetes", "DIABETES", "risk_CN", "diabetes"),
        ("BMI", "BMI_corrected", "risk_CN", "continuous"),
        ("Global cognition", "Global_Cognition_Composite", "severity_all", "continuous"),
        ("Memory composite", "Memory_Composite", "severity_all", "continuous"),
        ("GFAP", "GFAP", "biomarker_all", "positive"),
        ("p-tau181", "PTAU181", "biomarker_all", "positive"),
        ("NfL", "NFL", "biomarker_all", "positive"),
        ("Aβ42/40", "AB42_AB40", "biomarker_all", "positive"),
    ]
    rows, influential = [], []
    for label, col, scope, kind in specs:
        x = pd.to_numeric(d[col], errors="coerce")
        if kind == "positive": x = x.where(np.isfinite(x) & (x > 0))
        if kind == "diabetes": x = x.map({0: 0, 1: 1, 2: 1})
        if kind == "binary": x = x.where(x.isin([0, 1]))
        if col == "BMI_corrected": x = x.where(x.between(10, 100))
        if col == "BPSYS_AVG": x = x.where(x.between(70, 230))
        if col == "BPDIA_AVG": x = x.where(x.between(30, 140))
        mask = d.diagnosis_at_scan.eq("Normal") if scope == "risk_CN" else pd.Series(True, index=d.index)
        t = d.loc[mask, ["subject_id", "diagnosis_at_scan", "burden"]].copy()
        t["x"] = x[mask]
        t = t.dropna(subset=["x", "burden"])
        row = {"indicator": label, "scope": scope, "n": len(t), "CN": int(t.diagnosis_at_scan.eq("Normal").sum()),
               "MCI": int(t.diagnosis_at_scan.eq("MCI").sum()), "AD": int(t.diagnosis_at_scan.eq("AD").sum()),
               "status": "exploratory", "effect": np.nan, "ci_low": np.nan, "ci_high": np.nan,
               "spearman_rho": np.nan, "beta_without_top5_cooks": np.nan}
        if len(t) < 10 or t.x.nunique() < 2:
            row["status"] = "descriptive_only_insufficient_n_or_variation"
            rows.append(row); print(label, row["status"], len(t), flush=True); continue
        if kind in ("binary", "diabetes") and min(t.x.eq(0).sum(), t.x.eq(1).sum()) < 10:
            row["status"] = "descriptive_only_binary_cell_below_10"
            rows.append(row); print(label, row["status"], len(t), flush=True); continue
        if kind in ("binary", "diabetes"):
            xx = t.x.to_numpy(float)
            row["effect_unit"] = "burden proportion difference (1−0)"
        else:
            xx = ((t.x - t.x.mean()) / t.x.std(ddof=0)).to_numpy(float)
            row["effect_unit"] = "burden proportion per 1 SD indicator"
        fit = sm.OLS(t.burden.to_numpy(float), sm.add_constant(xx)).fit(cov_type="HC3")
        row["effect"] = float(fit.params[1]); row["ci_low"], row["ci_high"] = map(float, fit.conf_int()[1])
        if scope == "severity_all":
            row["spearman_rho"] = float(spearmanr(t.x, t.burden).statistic)
            cooks = fit.get_influence().cooks_distance[0]
            top = np.argsort(cooks)[-5:][::-1]
            influential.extend({"indicator": label, "subject_id": t.iloc[i].subject_id, "diagnosis": t.iloc[i].diagnosis_at_scan,
                                "cooks_distance": float(cooks[i])} for i in top)
            keep = np.ones(len(t), dtype=bool); keep[top] = False
            row["beta_without_top5_cooks"] = float(sm.OLS(t.burden.to_numpy(float)[keep], sm.add_constant(xx[keep])).fit(cov_type="HC3").params[1])
        rows.append(row); print(label, len(t), flush=True)
    rows.append({"indicator": "CDR", "scope": "severity_all", "n": 0, "status": "source_column_absent"})
    pd.DataFrame(rows).to_csv(OUT / "associations.csv", index=False)
    pd.DataFrame(influential).to_csv(OUT / "cognition_top5_cooks.csv", index=False)
    (OUT / "metadata.json").write_text(json.dumps({"cohort_n": len(d), "score": "frozen Z2 node-level three-PC |Z|>2 burden",
        "model": "unadjusted OLS HC3; exploratory CI only", "matched_visit": True,
        "risk_scope": "Normal only", "severity_scope": "all 217", "CDR": "not present in matched clinical source"}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__": main()
