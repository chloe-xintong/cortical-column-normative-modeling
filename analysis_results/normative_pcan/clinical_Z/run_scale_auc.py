"""S6-3 (post hoc, exploratory): aggregation scale and AD / MCI discrimination, PCA-N PC1 only.

Scales, fine to coarse: ico4 node, Schaefer 400 / 200 / 100 (7 networks), DK 68, lobe (hemisphere x 6 lobes,
12 regions), whole cortex. A region's value is the mean of its nodes' PC1 Z (Z2; CN out of fold).
Per scale, two participant-level measures:
  (a) mean_z      grand mean over regions of the region-mean Z (continuous, no threshold)
  (b) frac_gt2    fraction of regions with |Z'| > 2, Z' = region-mean Z re-standardised by the
                  older-CN mean and SD of that region (applied at every scale, including nodes)
AUC (AD vs CN, MCI vs CN) with percentile 95% CI from 10,000 bootstrap replicates resampled within
diagnosis (seed 20261207, one resample shared by every measure). Reference: DK region mean MD and node
thickness control burdens (B6). Cohort G (n = 177). All scales listed; none selected. Estimates and CI only.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd

from analysis_results.normative_pcan.aging_T.build_5d_forest import REGION_LOBE
from analysis_results.normative_pcan.clinical_Z import run_controls as rc

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
ATLAS = REPO / "analysis_results/spatial_scale_unified/atlas"
SCALES = ["Node (ico4)", "Schaefer 400", "Schaefer 200", "Schaefer 100", "DK 68", "Lobe", "Whole cortex"]


def scale_labels(nodes):
    hemi = nodes.hemisphere.astype(str).to_numpy()
    dk = nodes.dk_label_name.astype(str).to_numpy()
    bad = np.isin(dk, ["unknown", "corpuscallosum", "nan", ""])
    out = {"Node (ico4)": np.where(bad, "", np.arange(len(nodes)).astype(str))}
    for n in (400, 200, 100):
        lab = np.full(len(nodes), "", dtype=object)
        for h in ("lh", "rh"):
            ids, _, _ = fsio.read_annot(ATLAS / f"{h}.Schaefer2018_{n}Parcels_7Networks_order.annot")
            m = hemi == h
            v = ids[nodes.fsaverage_vertex_id.to_numpy(int)[m]]
            lab[m] = np.where(v > 0, [f"{h}_{x}" for x in v], "")
        out[f"Schaefer {n}"] = lab.astype(str)
    out["DK 68"] = np.where(bad, "", np.char.add(np.char.add(hemi, "_"), dk))
    lobe = np.array([REGION_LOBE.get(x, "") for x in dk])
    out["Lobe"] = np.where(bad | (lobe == ""), "", np.char.add(np.char.add(hemi, "_"), lobe))
    out["Whole cortex"] = np.where(bad, "", "cortex")
    return out


def main():
    z = np.load(OUT / "z2_pcan.npy")[:, :, 0].astype(float)
    f = pd.read_csv(OUT / "controls/participant_table_with_controls.csv")
    pos = pd.read_csv(REPO / "analysis_results/figure6_modeling/outputs/task6_r7/z_layer/positions.csv")
    nodes = pos.loc[pos.depth_index.eq(0)].sort_values("node_position").reset_index(drop=True)
    if len(nodes) != z.shape[1]:
        raise RuntimeError("Node metadata does not match z")
    cn = f.diagnosis_at_scan.eq("Normal").to_numpy()
    labs = scale_labels(nodes)
    counts, keys = {}, []
    for s in SCALES:
        regions = sorted(set(labs[s]) - {""})
        counts[s] = len(regions)
        if s == "Node (ico4)":
            rz = np.where(labs[s] != "", z, np.nan)[:, labs[s] != ""]
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rz = np.column_stack([np.nanmean(z[:, labs[s] == r], axis=1) for r in regions])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f[f"{s}|mean_z"] = np.nanmean(rz, axis=1)
            zs = (rz - np.nanmean(rz[cn], axis=0)) / np.nanstd(rz[cn], axis=0, ddof=1)
        v = np.isfinite(zs)
        f[f"{s}|frac_gt2"] = (v & (np.abs(zs) > 2)).sum(1) / v.sum(1)
        keys += [f"{s}|mean_z", f"{s}|frac_gt2"]
    keys += ["region_burden", "thickness_burden"]
    d = f.loc[f.cohort_G].reset_index(drop=True)
    dx = d.diagnosis_at_scan

    def aucs(dd):
        g = dd.diagnosis_at_scan
        return np.array([[rc.auc(dd.loc[g.eq(x), k].to_numpy(), dd.loc[g.eq("Normal"), k].to_numpy())
                          for x in ("AD", "MCI")] for k in keys])

    point = aucs(d)
    rng = np.random.default_rng(rc.SEED)
    groups = [np.flatnonzero(dx.eq(x)) for x in ("Normal", "MCI", "AD")]
    boot = np.stack([aucs(d.iloc[np.concatenate([rng.choice(x, len(x)) for x in groups])])
                     for _ in range(rc.DRAWS)])
    rows = []
    for i, k in enumerate(keys):
        scale, measure = k.split("|") if "|" in k else ("control", k)
        for j, contrast in enumerate(("AD vs CN", "MCI vs CN")):
            lo, hi = np.quantile(boot[:, i, j], [.025, .975])
            rows.append(dict(scale=scale, measure=measure, n_regions=counts.get(scale, np.nan), contrast=contrast,
                             auc=point[i, j], ci_low=lo, ci_high=hi, n=len(d), n_AD=int(dx.eq("AD").sum()),
                             n_MCI=int(dx.eq("MCI").sum()), n_CN=int(dx.eq("Normal").sum())))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "scale_auc.csv", index=False)
    (OUT / "scale_auc_metadata.json").write_text(json.dumps({
        "status": "post hoc exploratory (S6-3 extension, requested 2026-12-08 after the B6/B8 results)",
        "component": "PC1", "cohort": "G", "n_regions": counts, "draws": rc.DRAWS, "seed": rc.SEED,
        "schaefer_annot": "Schaefer2018_{100,200,400}Parcels_7Networks_order (fsaverage), label 0 excluded",
        "lobe_map": "build_5d_forest.REGION_LOBE (6 lobes) x hemisphere"}, indent=2))
    figure(t)
    print(t.round(3).to_string())


def figure(t):
    from analysis_results.normative_pcan.clinical_Z.make_fig6_clinical import OK, fig, save, INK
    f = fig("double", 62)
    axes = f.subplots(1, 2, sharey=True)
    x = np.arange(len(SCALES))
    for ax, contrast in zip(axes, ("AD vs CN", "MCI vs CN")):
        tt = t[t.contrast.eq(contrast)]
        for off, (m, lab, c, mk) in zip((-.08, .08), [("mean_z", "(a) Mean Z (continuous)", OK["blue"], "o"),
                                                       ("frac_gt2", "(b) Fraction |Z| > 2 (CN re-standardised)",
                                                        OK["purple"], "s")]):
            s = tt[tt.measure.eq(m)].set_index("scale").loc[SCALES]
            ax.errorbar(x + off, s.auc, yerr=[s.auc - s.ci_low, s.ci_high - s.auc], color=c, marker=mk, ms=3.5,
                        lw=.75, elinewidth=.75, capsize=1, label=lab, zorder=3)
        for m, lab, c, ls in (("region_burden", "DK region mean MD control", OK["orange"], "--"),
                              ("thickness_burden", "Node thickness control", OK["green"], ":")):
            r = tt[tt.measure.eq(m)].iloc[0]
            ax.axhline(r.auc, color=c, ls=ls, lw=.75, label=f"{lab} ({r.auc:.2f})", zorder=2)
        ax.axhline(.5, color=INK, lw=.5, ls="-", alpha=.3, zorder=1)
        n = tt.iloc[0]
        ax.set(xticks=x, title=f"{contrast} ({'AD' if contrast.startswith('AD') else 'MCI'} $n$ = "
                                f"{n.n_AD if contrast.startswith('AD') else n.n_MCI}, CN $n$ = {n.n_CN})")
        ax.set_xticklabels(["Node\n(4,687)", "Schaefer\n400", "Schaefer\n200", "Schaefer\n100", "DK\n68",
                            "Lobe\n(12)", "Whole\ncortex"], fontsize=5.5)
        ax.set_xlabel("Aggregation scale (fine → coarse; number of units)")
    axes[0].set_ylabel("AUC (95% bootstrap CI)")
    h, l = axes[0].get_legend_handles_labels()
    f.legend(h, l, loc="outside upper center", ncol=2, fontsize=5.5)
    save(f, "FigS6_3_scale_auc", t, """
Aggregation scale and discrimination (post hoc, exploratory; PCA-N PC1, cohort G, n = 177). For each scale, a
region's value is the mean of its nodes' PC1 Z (Z2, CN out of fold). Blue, (a) mean over regions of the region-mean
Z (continuous); purple, (b) fraction of regions with |Z| > 2 after re-standardising each region by the older-CN mean
and SD. Number of units below each scale; lobe = hemisphere × 6 lobes. Bars, percentile 95% CI from 10,000 participant
bootstrap replicates resampled within diagnosis. Horizontal lines: AUC of the DK region mean MD and node thickness
control burdens. All scales are shown; none was selected. AD n = 6.""")


if __name__ == "__main__":
    main()
