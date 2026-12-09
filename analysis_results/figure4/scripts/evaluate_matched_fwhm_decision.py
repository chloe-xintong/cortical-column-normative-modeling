#!/usr/bin/env python3
"""Apply the pre-specified matched-FWHM decision rule for Figure 4B.

See ``config/matched_fwhm_preregistration.md``. Inputs are the outputs of
``validate_acquisition_sampling_null.py`` run with every FWHM condition, and
``audits/psf_basis/matched_fwhm.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def tipping_point(table: pd.DataFrame, column: str) -> float | None:
    """Smallest FWHM where the CI lower bound is <= 0 (linear interpolation)."""
    table = table.sort_values("psf_fwhm_mm")
    x, y = table.psf_fwhm_mm.to_numpy(float), table[column].to_numpy(float)
    if y[0] <= 0:
        return float(x[0])
    for i in range(1, len(x)):
        if y[i] <= 0:
            return float(x[i - 1] + (x[i] - x[i - 1]) * y[i - 1] / (y[i - 1] - y[i]))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--matched-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    matched = json.loads(args.matched_json.read_text())
    fwhm = float(matched["matched_fwhm_mm"])
    nearest = pd.read_csv(args.cohort_dir / "figure4B_nearest_bin_gain_summary.csv")
    auc = pd.read_csv(args.cohort_dir / "figure4B_local_excess_auc_group_summary.csv")
    row = nearest.loc[np.isclose(nearest.psf_fwhm_mm, fwhm)]
    if len(row) != 1:
        raise ValueError(f"Matched FWHM {fwhm} mm not among conditions {nearest.psf_fwhm_mm.tolist()}")
    row = row.iloc[0]
    retained = bool(row.gain_bootstrap_ci_low > 0)
    tip_near = tipping_point(nearest, "gain_bootstrap_ci_low")
    tip_auc = tipping_point(auc, "auc_residual_local_excess_0_10_mm_bootstrap_ci_low")
    decision = {
        "matched_fwhm": matched,
        "primary_endpoint": "0-2 mm real_minus_null_local_excess, median across subjects",
        "matched_n_subjects": int(row.n_subjects),
        "matched_gain_median": float(row.gain_median),
        "matched_gain_ci": [float(row.gain_bootstrap_ci_low), float(row.gain_bootstrap_ci_high)],
        "original_conclusion_retained": retained,
        "conclusion": ("Original conclusion retained: local excess similarity exceeds the "
                       "matched-smoothness acquisition null." if retained else
                       "Rewrite: local similarity is consistent with the degree explainable "
                       "by acquisition smoothing."),
        "tipping_point_fwhm_mm_0_2mm": tip_near if tip_near is not None
        else f"> {nearest.psf_fwhm_mm.max():g}",
        "tipping_point_fwhm_mm_auc_0_10mm_secondary": tip_auc if tip_auc is not None
        else f"> {auc.psf_fwhm_mm.max():g}",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "figure4B_matched_fwhm_decision.json").write_text(json.dumps(decision, indent=2))
    table = nearest.merge(auc[["psf_fwhm_mm", "auc_residual_local_excess_0_10_mm_median",
                               "auc_residual_local_excess_0_10_mm_bootstrap_ci_low",
                               "auc_residual_local_excess_0_10_mm_bootstrap_ci_high"]],
                          on="psf_fwhm_mm")
    table["is_matched"] = np.isclose(table.psf_fwhm_mm, fwhm)
    table.to_csv(args.output_dir / "figure4B_fwhm_sensitivity_table.csv", index=False)
    print(table.to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
