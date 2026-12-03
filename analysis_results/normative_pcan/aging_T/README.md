# NM-PCA aging T analysis

Preregistration commit: `6777b20`. The descriptive A1/A2 implementation is `run_descriptive.py`. It verifies the frozen PC2 loading orientation before scoring, flips PC2 so positive means outer > inner, recomputes young-CN leave-one-out T, and scores older CN from the 37-person young reference. The age bands come directly from `v4z.AGE_BANDS`.

Outputs ending in `point_estimates.csv` are descriptive only. The required two-sample bootstrap CIs and A3–A8 are outstanding; no regional inference should be drawn from these files. Cohort: 37 young CN and 156 older CN. D0343 has invalid sex coding and is excluded by the existing Figure 6 cohort definition. Existing frozen outputs are unchanged.

