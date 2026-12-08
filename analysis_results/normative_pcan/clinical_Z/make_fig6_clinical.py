"""Fig 6 (clinical): a burden distribution, b primary tests, c controls, d examples and overlap, e cognitive domains.

Cognition analyses use cohort G (CN + MCI + AD, n = 177): user decision 2026-12-08,
a deviation from the preregistered cohort C (n = 217); the C result is kept as a sensitivity.
Style follows the Paper 1 summary notebook (sizes in mm, 7/6 pt text, Okabe-Ito colours).
Inputs: participant_table.csv, z2_pcan.npy, controls/*.csv, cognition_domain_results_G.csv.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from analysis_results.figure6_modeling import fig7_r7
from analysis_results.figure6_modeling.fig6c_bootstrap import node_figure

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
REPO = OUT.parents[2]
MM = 1 / 25.4
W = {"single": 89, "double": 183}
INK = "#000000"
OK = {"blue": "#0072B2", "orange": "#E69F00", "vermillion": "#D55E00", "green": "#009E73", "gray": "#999999",
      "sky": "#56B4E9", "purple": "#CC79A7"}
DX = [("Normal", "CN", OK["blue"]), ("MCI", "MCI", OK["orange"]), ("AD", "AD", OK["vermillion"])]
MEAS = [("burden", "Column × depth\n(PCA-N)", OK["blue"], "o"),
        ("region_burden", "DK region\nmean MD", OK["orange"], "^"),
        ("thickness_burden", "Node\nthickness", OK["green"], "s")]
ERR, MS = .75, 3.5
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "legend.frameon": False, "axes.linewidth": .5, "lines.linewidth": .75,
    "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": .02})


def fig(width, h, **kw):
    return plt.figure(figsize=(W[width] * MM, h * MM), layout="constrained", **kw)


def ci(ax, x, y, lo, hi, color, horizontal=False, marker="o", open_=False, **kw):
    e = np.abs(np.vstack([np.subtract(x if horizontal else y, lo), np.subtract(hi, x if horizontal else y)]))
    st = dict(fmt=marker, color=color, ecolor=color, elinewidth=ERR, capsize=1, capthick=ERR, markersize=MS,
              mec=color, mfc="white" if open_ else color, markeredgewidth=ERR, zorder=3)
    st.update(kw)
    return ax.errorbar(x, y, xerr=e, **st) if horizontal else ax.errorbar(x, y, yerr=e, **st)


def vref(ax, v=0, axis="v"):
    (ax.axvline if axis == "v" else ax.axhline)(v, color=INK, lw=.5, ls="--", zorder=1)


def save(f, name, data=None, caption=""):
    FIG.mkdir(exist_ok=True)
    f.savefig(FIG / f"{name}.pdf"); f.savefig(FIG / f"{name}.png")
    plt.close(f)
    if data is not None:
        data.to_csv(FIG / f"{name}.data.csv", index=False)
    (FIG / f"{name}.caption.txt").write_text(caption.strip() + "\n")


# ------------------------------------------------------------------ results
def primary_G(frame):
    """P1a, P1b (cohort G, unchanged) and P2 in cohort G; Holm over the three."""
    r = fig7_r7.all_tests(frame, "burden", cohort="cohort_G")
    ph = multipletests([r[t]["p_value"] for t in ("P1a", "P1b", "P2")], method="holm")[1]
    for t, p in zip(("P1a", "P1b", "P2"), ph):
        r[t]["p_holm"] = float(p)
    sens = fig7_r7.cognition_test(frame, "burden")["P2"]                       # preregistered cohort C
    dx = fig7_r7.cognition_test(frame, "burden", cohort="cohort_G", adjust_dx=True)["P2"]
    cn = frame.assign(cohort_CN=frame.cohort_G & frame.diagnosis_at_scan.eq("Normal"))
    cn_only = fig7_r7.cognition_test(cn, "burden", cohort="cohort_CN")["P2"]
    rows = fig7_r7.flatten(r, "primary (cognition in G)")
    rows += [{"analysis": "sensitivity: P2 in preregistered C", "test": "P2", **sens},
             {"analysis": "sensitivity: P2 in G + diagnosis", "test": "P2", **dx},
             {"analysis": "sensitivity: P2 in older CN only", "test": "P2", **cn_only}]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "primary_results_cognitionG.csv", index=False)
    return out


# ------------------------------------------------------------------ panels
def panel_a(frame):
    d = frame.loc[frame.cohort_G]
    f = fig("single", 55); ax = f.add_subplot()
    rng = np.random.default_rng(1)
    rows = []
    for i, (code, lab, c) in enumerate(DX):
        v = 100 * d.loc[d.diagnosis_at_scan.eq(code), "burden"].to_numpy()
        ax.boxplot(v, positions=[i], widths=.5, showfliers=False, medianprops=dict(color=INK, lw=.75),
                   boxprops=dict(lw=.5), whiskerprops=dict(lw=.5), capprops=dict(lw=.5))
        ax.scatter(i + rng.uniform(-.18, .18, len(v)), v, s=6, color=c, alpha=.7, lw=0, zorder=3)
        rows.append(dict(group=lab, n=len(v), median_pct=np.median(v), q1=np.percentile(v, 25), q3=np.percentile(v, 75)))
    ax.set(xticks=range(3), xticklabels=[f"{lab}\n$n$ = {r['n']}" for (_, lab, _), r in zip(DX, rows)],
           ylabel="Deviation burden (% of column ×\ncomponent values beyond ±2)", xlim=(-.6, 2.6))
    ax.set_ylim(bottom=0)
    save(f, "Fig6a_burden_distribution", pd.DataFrame(rows), """
Distribution of deviation burden by diagnosis (cohort G, n = 177). Burden is the percentage of valid node × component
values (PCA-N PC1–PC3, Z2 normative model) with |Z| > 2. CN Z scores are out of fold. Points, participants; boxes,
median and interquartile range; whiskers, 1.5 × IQR.""")


def panel_b(res):
    p = res[res.analysis.eq("primary (cognition in G)")].set_index("test")
    f = fig("single", 42)
    gs = f.add_gridspec(1, 2, width_ratios=[1.6, 1])
    ax, ax2 = f.add_subplot(gs[0]), f.add_subplot(gs[1])
    for i, (t, lab, c) in enumerate([("P1a", "MCI − CN", OK["orange"]), ("P1b", "AD − CN", OK["vermillion"])]):
        r = p.loc[t]
        ci(ax, r.estimate_pp, i, r.ci_low_pp, r.ci_high_pp, c, horizontal=True)
        ax.text(1.02, i, f"$p$ (Holm) = {r.p_holm:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=5.5)
    ax.set(yticks=[0, 1], yticklabels=["MCI − CN", "AD − CN"], ylim=(-.6, 1.6), xlabel="Δ burden (percentage points)")
    ax.invert_yaxis()
    r = p.loc["P2"]
    ci(ax2, r.estimate, 0, r.ci_low, r.ci_high, OK["blue"], horizontal=True)
    ax2.text(1.02, 0, f"$p$ (Holm) = {r.p_holm:.2f}", transform=ax2.get_yaxis_transform(), va="center", fontsize=5.5)
    ax2.set(yticks=[0], yticklabels=["Cognition"], ylim=(-.6, .6), xlabel="β per SD burden")
    for a in (ax, ax2):
        vref(a)
    save(f, "Fig6b_primary_tests", res, f"""
Primary tests (cohort G: {int(p.loc['P1a'].n)} participants; CN 156, MCI 15, AD 6). Left, adjusted difference in
burden (percentage points), MCI − CN and AD − CN; right, global cognition per 1 SD higher burden (SD within G).
Models: OLS with age, sex and valid coverage; bars, 95% CI (HC3). Holm correction over the three tests.
AD is descriptive (n = 6). The cognition test uses cohort G instead of the preregistered cohort C (n = 217);
C gives β = {res.set_index('analysis').loc['sensitivity: P2 in preregistered C', 'estimate']:.3f}
[{res.set_index('analysis').loc['sensitivity: P2 in preregistered C', 'ci_low']:.3f},
{res.set_index('analysis').loc['sensitivity: P2 in preregistered C', 'ci_high']:.3f}].""")


def panel_c():
    est = pd.read_csv(OUT / "controls/control_comparison.csv")
    dif = pd.read_csv(OUT / "controls/control_paired_differences.csv")
    metrics = [("P1a_MCI_minus_CN_sd", "MCI − CN\n(CN SD)", 0), ("P1b_AD_minus_CN_sd", "AD − CN\n(CN SD)", 0),
               ("P2_beta_per_cn_sd", "Cognition β\nper CN SD", 0), ("AUC_MCI_vs_CN", "AUC\nMCI vs CN", .5),
               ("AUC_AD_vs_CN", "AUC\nAD vs CN", .5)]
    f = fig("double", 48)
    axes = f.subplots(1, len(metrics))
    for ax, (m, lab, ref) in zip(axes, metrics):
        for j, (meas, mlab, c, mk) in enumerate(MEAS):
            r = est[(est.measure == meas) & (est.metric == m)].iloc[0]
            ci(ax, j, r.estimate, r.ci_low, r.ci_high, c, marker=mk, open_=j > 0)
        vref(ax, ref, "h")
        ax.set(xticks=range(3), xticklabels=[x[1] for x in MEAS], xlim=(-.5, 2.5), title=lab)
        ax.tick_params(axis="x", labelsize=5, rotation=90)
    save(f, "Fig6c_control_comparison", est, f"""
Comparison with conventional deviation measures (cohort G, n = 177). Column × depth: PCA-N/Z2 burden (filled
circles); DK region mean MD: Z2 model of the depth- and region-averaged log MD in 68 DK regions with region mean
thickness, no spatial pooling (open triangles); node thickness: Z2 model of ico4 FreeSurfer thickness, 5 mm pooling
(open squares). All three use the 193-CN all-age reference, CN 5-fold out-of-fold scoring and |Z| > 2 burden;
burden is standardised in older CN. Group differences and cognition β, OLS with age, sex and coverage, 95% CI
(HC3); AUC, percentile 95% CI from 10,000 participant bootstrap replicates (within diagnosis, seed 20261207).
Paired column − control differences: see control_paired_differences.csv.""")
    return dif


def examples_G(frame):
    """B9 rule applied in cohort G (user decision): P10/P50/P90 of cognition plus lowest-cognition AD."""
    g = frame.assign(cohort_C=frame.cohort_G)
    return fig7_r7.select_examples(g)


def panel_d(frame, z):
    pos = pd.read_csv(REPO / "analysis_results/figure6_modeling/outputs/task6_r7/z_layer/positions.csv")
    nodes = pos.loc[pos.depth_index.eq(0)].sort_values("node_position").reset_index(drop=True)
    if len(nodes) != z.shape[1]:
        raise RuntimeError("Node metadata does not match z array")
    ex = examples_G(frame)
    ex.to_csv(FIG / "Fig6d_examples.csv", index=False)
    idx = {s: i for i, s in enumerate(frame.subject_id)}
    panels = []
    for r in ex.itertuples():
        zi = z[idx[r.subject_id]]
        lab = "CN" if r.diagnosis_at_scan == "Normal" else r.diagnosis_at_scan
        for j in (0, 1):
            panels.append((f"{r.subject_id} ({lab}, cognition {r.global_cognition:.2f}, burden {100*r.burden:.1f}%)"
                           f" | PC{j+1} Z", zi[:, j], 3., "coolwarm"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        node_figure(FIG / "Fig6d_individual_maps.png", panels, nodes)
        panels, rows = [], []
        for code, lab, _ in DX:
            sel = [idx[s] for s in frame.loc[frame.cohort_G & frame.diagnosis_at_scan.eq(code), "subject_id"]]
            for j in (0, 1):
                zz = z[sel][:, :, j]
                frac = np.nanmean(np.where(np.isfinite(zz), zz > 2, np.nan), axis=0)
                panels.append((f"{lab} (n = {len(sel)}) | PC{j+1}: fraction Z > 2", frac, .25, "viridis", 0.))
                rows.append(dict(group=lab, pc=j + 1, n=len(sel), median_node_fraction=np.nanmedian(frac),
                                 max_node_fraction=np.nanmax(frac)))
        node_figure(FIG / "Fig6d_overlap_maps.png", panels, nodes)
    pd.DataFrame(rows).to_csv(FIG / "Fig6d_overlap_maps.data.csv", index=False)
    (FIG / "Fig6d.caption.txt").write_text(
        "Individual deviation maps and overlap. Top, four participants selected by rule (cohort G): nearest the "
        "10th, 50th and 90th percentile of global cognition, plus the AD participant with the lowest cognition "
        "(ties by ID); PC1 and PC2 Z maps (Z2, CN out of fold). Bottom, fraction of participants with Z > 2 at "
        "each node, PC1 and PC2, for CN, MCI and AD. The preregistered rule selects in cohort C; selection here "
        "follows the cohort-G decision.\n")
    return ex


def panel_e():
    d = pd.read_csv(OUT / "cognition_domain_results_G.csv")
    doms = list(dict.fromkeys(d.domain))
    f = fig("single", 55); ax = f.add_subplot()
    for k, (mdl, c, mk, lab) in enumerate([("R7-B covariates", OK["blue"], "o", "Age, sex, coverage"),
                                           ("plus diagnosis sensitivity", OK["orange"], "s", "+ diagnosis")]):
        g = d[d.model.eq(mdl)].set_index("domain").loc[doms]
        ci(ax, g.standardized_beta, np.arange(len(doms)) + (k - .5) * .3, g.standardized_ci_low,
           g.standardized_ci_high, c, horizontal=True, marker=mk, label=lab)
    vref(ax)
    ax.set(yticks=range(len(doms)), yticklabels=[f"{x.replace('_', ' ')}\n$n$ = {n}" for x, n in
                                                 zip(doms, d.drop_duplicates("domain").n)],
           xlabel="Standardised β per SD burden", ylim=(-.6, len(doms) - .4))
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    save(f, "Fig6e_cognitive_domains", d, """
Deviation burden and the five cognitive domains of the Global Cognition Composite (cohort G, complete cases). Memory,
UDSBENTD; executive function, TRAILB; processing speed, TRAILA; language, ANIMALS and UDS verbal fluency; visuospatial,
UDSBENTC. β is the change in the domain score (in domain SD) per 1 SD higher burden; bars, 95% CI (HC3). Blue, age,
sex and coverage; orange, additionally adjusted for diagnosis. Exploratory, no multiplicity correction.""")


def cognition_checks(frame):
    """Checks for the cohort-G cognition model: GCC distribution, burden vs GCC by diagnosis,
    five largest Cook's distances and refit without them, Spearman rank correlation."""
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr
    d = frame.loc[frame.cohort_G & frame.global_cognition.notna()].copy()
    d["burden_z"] = (d.burden - d.burden.mean()) / d.burden.std(ddof=0)
    fit = smf.ols(fig7_r7.COG_FORMULA, d).fit(cov_type="HC3")
    cook = fit.get_influence().cooks_distance[0]
    d["cooks_distance"] = cook
    top = d.nlargest(5, "cooks_distance")
    rows = [dict(check="full model", n=int(fit.nobs), estimate=fit.params.burden_z,
                 ci_low=fit.conf_int().loc["burden_z"].iloc[0], ci_high=fit.conf_int().loc["burden_z"].iloc[1])]
    rest = d.drop(top.index)
    r = fig7_r7.cognition_test(rest.assign(all_=True), "burden", cohort="all_")["P2"]
    rows.append(dict(check="without top-5 Cook's distance (burden re-standardised)", n=r["n"], estimate=r["estimate"],
                     ci_low=r["ci_low"], ci_high=r["ci_high"]))
    for lab, sub in (("Spearman rho, G", d), ("Spearman rho, older CN", d[d.diagnosis_at_scan.eq("Normal")]),
                     ("Spearman rho, G without top-5 Cook's", rest)):
        rho = spearmanr(sub.burden, sub.global_cognition)
        b = np.random.default_rng(20261208).integers(len(sub), size=(10_000, len(sub)))
        x, y = sub.burden.to_numpy(), sub.global_cognition.to_numpy()
        boot = [spearmanr(x[i], y[i])[0] for i in b]
        rows.append(dict(check=lab, n=len(sub), estimate=rho[0], ci_low=np.quantile(boot, .025),
                         ci_high=np.quantile(boot, .975)))
    checks = pd.DataFrame(rows)
    checks.to_csv(OUT / "cognition_checks_G.csv", index=False)
    top[["subject_id", "diagnosis_at_scan", "age_at_scan", "global_cognition", "burden", "cooks_distance"]].to_csv(
        OUT / "cognition_top5_cooks_G.csv", index=False)

    f = fig("double", 55)
    a1, a2 = f.subplots(1, 2, gridspec_kw=dict(width_ratios=[1, 1.3]))
    bins = np.linspace(d.global_cognition.min(), d.global_cognition.max(), 30)
    for code, lab, c in DX:
        v = d.loc[d.diagnosis_at_scan.eq(code), "global_cognition"]
        a1.hist(v, bins=bins, color=c, alpha=.7, label=f"{lab} ($n$ = {len(v)})", lw=0)
    a1.set(xlabel="Global Cognition Composite", ylabel="Participants")
    a1.legend(loc="upper left")
    for code, lab, c in DX:
        s = d.diagnosis_at_scan.eq(code)
        a2.scatter(100 * d.burden[s], d.global_cognition[s], s=8, color=c, lw=0, alpha=.8, label=lab, zorder=3)
    for t in top.itertuples():
        a2.scatter(100 * t.burden, t.global_cognition, s=30, facecolor="none", edgecolor=INK, lw=.5, zorder=4)
        a2.annotate(t.subject_id, (100 * t.burden, t.global_cognition), xytext=(3, 2), textcoords="offset points",
                    fontsize=5)
    a2.set(xlabel="Deviation burden (%)", ylabel="Global Cognition Composite")
    a2.legend(loc="lower left")
    rho = checks.set_index("check").loc["Spearman rho, G"]
    a2.text(.98, .02, f"Spearman ρ = {rho.estimate:.2f} [{rho.ci_low:.2f}, {rho.ci_high:.2f}]", ha="right",
            va="bottom", transform=a2.transAxes, fontsize=6)
    save(f, "FigS6_cognition_checks", checks, """
Checks for the cognition model (cohort G, n = 177). Left, distribution of the Global Cognition Composite by diagnosis.
Right, deviation burden against global cognition, coloured by diagnosis; open circles, the five participants with the
largest Cook's distance in the primary cognition model (age, sex, coverage). Spearman ρ with percentile 95% CI from
10,000 participant bootstrap replicates. Refit without the five and rank correlations: cognition_checks_G.csv.""")
    print(checks.round(3).to_string()); print(top[["subject_id", "diagnosis_at_scan", "global_cognition", "burden",
                                                   "cooks_distance"]].round(3).to_string())


def main():
    frame = pd.read_csv(OUT / "controls/participant_table_with_controls.csv")
    z = np.load(OUT / "z2_pcan.npy")
    FIG.mkdir(exist_ok=True)
    res = primary_G(frame)
    import sys
    if "--checks-only" in sys.argv:
        return cognition_checks(frame)
    panel_a(frame); panel_b(res); dif = panel_c(); ex = panel_d(frame, z); panel_e(); cognition_checks(frame)
    print(res.drop(columns=["se_hc3"], errors="ignore").round(4).to_string())
    print(dif.round(3).to_string())
    print(ex[["rule", "subject_id", "diagnosis_at_scan", "global_cognition", "burden"]].to_string())


if __name__ == "__main__":
    main()
