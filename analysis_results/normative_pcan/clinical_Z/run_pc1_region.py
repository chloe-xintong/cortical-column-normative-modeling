"""Spatial scale vs measurement: PCA-N PC1 Z averaged within the 68 DK regions, then burden; AD/MCI vs CN AUC.

Region mean of node PC1 Z (Z2, CN out of fold). Two burdens (fraction of the 68 regions):
  raw    |region-mean Z| > 2 (averaging shrinks the SD below 1, so this threshold is conservative)
  cn_std region-mean Z re-standardised by the older-CN (OOF) mean and SD of that region, then |.| > 2
Compared with node-level PC1 burden and the DK region mean MD control. Cohort G; AUC with percentile
95% CI from 10,000 bootstrap replicates resampled within diagnosis (seed 20261207, one resample shared
by all measures, so differences are paired). Exploratory: estimates and CI only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.normative_pcan.clinical_Z import run_controls as rc

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]


def main():
    z = np.load(OUT / "z2_pcan.npy")[:, :, 0]
    f = pd.read_csv(OUT / "controls/participant_table_with_controls.csv")
    pos = pd.read_csv(REPO / "analysis_results/figure6_modeling/outputs/task6_r7/z_layer/positions.csv")
    nodes = pos.loc[pos.depth_index.eq(0)].sort_values("node_position").reset_index(drop=True)
    names = nodes.dk_label_name.astype(str)
    labels = (nodes.hemisphere.astype(str) + "_" + names).to_numpy()
    labels[names.isin(["unknown", "corpuscallosum", "nan", ""]).to_numpy()] = ""
    regions = sorted(set(labels) - {""})
    if len(regions) != 68 or len(nodes) != z.shape[1]:
        raise RuntimeError("Region / node alignment failed")
    with np.errstate(invalid="ignore"):
        rz = np.column_stack([np.nanmean(z[:, labels == r], axis=1) for r in regions])
    cn = f.diagnosis_at_scan.eq("Normal").to_numpy()
    rz_std = (rz - np.nanmean(rz[cn], axis=0)) / np.nanstd(rz[cn], axis=0, ddof=1)
    for name, a in (("pc1_region_raw", rz), ("pc1_region_cn_std", rz_std)):
        v = np.isfinite(a)
        f[name] = (v & (np.abs(a) > 2)).sum(1) / v.sum(1)
    d = f.loc[f.cohort_G].reset_index(drop=True)
    meas = [("pc1_two_sided", "PC1, node level"), ("pc1_region_raw", "PC1, DK region mean of Z (±2)"),
            ("pc1_region_cn_std", "PC1, DK region mean of Z, CN re-standardised (±2)"),
            ("region_burden", "DK region mean MD control")]
    keys = [m for m, _ in meas]
    def aucs(dd):
        dx = dd.diagnosis_at_scan
        return {m: [None] * 3 + [rc.auc(dd.loc[dx.eq(g), m].to_numpy(), dd.loc[dx.eq("Normal"), m].to_numpy())
                                 for g in ("MCI", "AD")] for m in keys}
    point = aucs(d)
    rng = np.random.default_rng(rc.SEED)
    groups = [np.flatnonzero(d.diagnosis_at_scan.eq(x)) for x in ("Normal", "MCI", "AD")]
    boot = np.empty((rc.DRAWS, len(keys), 2))
    for i in range(rc.DRAWS):
        r = aucs(d.iloc[np.concatenate([rng.choice(x, len(x)) for x in groups])])
        boot[i] = [r[m][3:5] for m in keys]
    rows = []
    for j, (m, lab) in enumerate(meas):
        cnv = 100 * d.loc[d.diagnosis_at_scan.eq("Normal"), m]
        for k, metric in enumerate(("AUC_MCI_vs_CN", "AUC_AD_vs_CN")):
            lo, hi = np.quantile(boot[:, j, k], [.025, .975])
            rows.append(dict(measure=m, label=lab, metric=metric, estimate=point[m][3 + k], ci_low=lo, ci_high=hi,
                             cn_median_burden_pct=cnv.median(), cn_zero_burden_fraction=(cnv == 0).mean()))
    for j, (m, lab) in enumerate(meas[1:], start=1):
        dl = boot[:, j, 1] - boot[:, 0, 1]
        rows.append(dict(measure=m, label=f"{lab} minus PC1 node level", metric="AUC_AD_vs_CN difference",
                         estimate=point[m][4] - point["pc1_two_sided"][4], ci_low=np.quantile(dl, .025),
                         ci_high=np.quantile(dl, .975)))
    dl = boot[:, 3, 1] - boot[:, 2, 1]
    rows.append(dict(measure="region_burden", label="Region MD control minus PC1 region (CN re-standardised)",
                     metric="AUC_AD_vs_CN difference", estimate=point["region_burden"][4] - point["pc1_region_cn_std"][4],
                     ci_low=np.quantile(dl, .025), ci_high=np.quantile(dl, .975)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pc1_region_auc.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
