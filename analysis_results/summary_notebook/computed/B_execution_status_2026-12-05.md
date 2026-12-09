# B execution status, 2026-12-05

This is an execution record, not an inference report. Updated after the
2026-12-05 job checks and repairs. Existing user changes were not overwritten.

| Task | Status | Evidence / next dependency |
|---|---|---|
| R1 V2 | FWHM amendment committed (`231e47b`); simulation not run | Primary 2.12 mm, b0 sensitivity 1.69 mm. No V2 forward-simulation implementation/output found. |
| R2 Figure 4 | 2.12 and 1.69 mm numerical decisions complete; full b0 plot rerun running | Both conditions have 325/325 source completions. The first 1.69-mm summary wrote numeric CSVs but failed in plotting because the line-style map only covered four FWHM values. Fixed in `88c5991`; rerun job 377599. Both decision files are under `analysis_results/figure4/f3_fwhm/`. |
| R3 A8 | Complete, with disclosed post-failure numerical repair | 2,000/2,000 draws; summary job 377598 completed. Regional inference 204 rows and node/bootstrap tables written. Metadata records 199 draws with 656 young-SD fallback cells and 25 draws with 78 full-CN-delta fallback cells. |
| R4 A9 | Ready for implementation, not run | Must reuse the completed A8 replicates; A9-specific geometry/CSF quintile and spin analyses have not been run. |
| R5 comparison model | Not run | R7-B registration commit `6777b20` at 17:19:54 precedes clinical-result commit `9399189` at 17:43:51 on 2026-12-03. |
| R6 unified rerun | Existing results inspected; no new rerun | PRE-NM `STOP2_REPORT.md` gives 193-person task 3 outputs and comparisons. |
| R7 N1 | Not run | PRE-NM STOP2 states tasks 4–9b had not started. |
| R8 A1–A3 bootstrap | Not run | Point estimates exist, bootstrap intervals do not. |
| R9 N2+A7 | Not run | Requires split-half and null runs. |
| R10 depth contrast sensitivity | Not run | Requires region-level FDR and protocol/curvature models. |
| R11 readout audit | Not run | PRE-NM task 2 has five-person check, with 14 failing subject-depth checks. |
| R12 MDE+V10 | Not run | Needs paired loss-bootstrap summary and registration-shift resampling. |

Figure 4 main 2.12-mm result: median nearest-bin gain 0.015929371,
bootstrap 95% CI [0.01519179325, 0.0172535925], with the prespecified
decision retaining the original conclusion. Tipping point: 4.3768 mm.

Figure 4 b0 1.69-mm sensitivity: median nearest-bin gain 0.0280250305,
bootstrap 95% CI [0.0267550795, 0.0293547215]; the same decision is retained.
The full 11-condition grid gives a tipping point of 4.3729 mm.

A8 failure details and fallback rule are disclosed in
`analysis_results/normative_pcan/aging_T/A8_BOOTSTRAP_SD_AMENDMENT_2026-12-05.md`.
The successful original draws were preserved. Both fallback counts were
reported by the completed summary job.
