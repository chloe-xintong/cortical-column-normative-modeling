# NM-PCA aging T analysis

Preregistration commit: `6777b20`. The descriptive A1/A2 implementation is `run_descriptive.py`. It verifies the frozen PC2 loading orientation before scoring, flips PC2 so positive means outer > inner, recomputes young-CN leave-one-out T, and scores older CN from the 37-person young reference. The age bands come directly from `v4z.AGE_BANDS`.

Outputs ending in `point_estimates.csv` are descriptive only. `run_a8_point.py` fits the preregistered all-CN Z2 mean model and writes whole-cortex and reconstructed depth trajectories plus the node-level 55–75 delta in raw PC units and young-SD T-equivalent units. The A8 whole-cortex point estimates in T-equivalent units are PC1 +0.347, PC2 +0.217, PC3 +0.171. These are not interval estimates.

The required two-sample bootstrap CIs, A4–A7, and A8 bootstrap regional inference/maps are outstanding; no regional inference should be drawn from these files. Cohort: 37 young CN and 156 older CN. D0343 has invalid sex coding and is excluded by the existing Figure 6 cohort definition. Existing frozen outputs are unchanged.

