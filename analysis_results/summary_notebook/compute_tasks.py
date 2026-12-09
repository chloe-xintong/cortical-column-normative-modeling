"""Reproducible C0-C7 descriptive computations. Run from the repository root.

Only writes into summary_notebook/computed. Missing inputs skip a task; failed
shape or numerical assertions stop the run so the source can be inspected.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "computed"
N = 4687


def align_pc2_sign(u):
    assert u.shape == (21, 3), u.shape
    u = u.copy()
    flipped = u[:7, 1].mean() < u[14:, 1].mean()
    if flipped:
        u[:, 1] *= -1
    assert u[:7, 1].mean() > u[14:, 1].mean()
    print("PC2 flipped:", flipped)
    return u, flipped


def prepare():
    from analysis_results.figure6_modeling import v4z, task4

    c = v4z.cohort(False)
    logmd = task4.transform_profiles(c["y"], "log")
    thick = c["thick"]
    young = ~c["older"]
    print("logmd", logmd.shape, "thick", thick.shape,
          "subjects", len(c["ids"]), "young", int(young.sum()))
    assert logmd.shape == (len(c["ids"]), N, 21)
    assert thick.shape == (len(c["ids"]), N)
    assert young.sum() == 37
    path = ROOT / "analysis_results/figure6_modeling/outputs/pca_n/basis_loadings.csv"
    if not path.exists():
        print("未找到", path)
        return None
    u = pd.read_csv(path)[["PC1", "PC2", "PC3"]].to_numpy()
    print("U", u.shape)
    u, flipped = align_pc2_sign(u)
    meta = c.get("paths")
    return c, logmd, thick, young, u, flipped


def c1(data):
    _, logmd, _, young, u, _ = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(logmd[young], axis=0)
    print("C1 mean profile", m.shape)
    assert m.shape == (N, 21)
    valid = np.isfinite(m).all(axis=1)
    s = np.full((N, 3), np.nan)
    s[valid] = m[valid] @ u
    before = np.nanmean(s, axis=0)
    centered = s - before
    print("C1 scores", centered.shape, "valid", valid.sum(), "before", before,
          "centered means", np.nanmean(centered, axis=0))
    assert valid.sum() > 4000
    assert np.max(np.abs(np.nanmean(centered, axis=0))) < 1e-10
    pd.DataFrame({"node": np.arange(N), "valid": valid,
                  **{f"pc{i+1}": centered[:, i] for i in range(3)}}).to_csv(
                      OUT / "C1_node_scores_centered.csv", index=False)
    pd.DataFrame([{"pc": f"pc{i+1}", "limit": max(abs(np.nanpercentile(centered[:, i], 2)),
                                                       abs(np.nanpercentile(centered[:, i], 98))),
                   "mean_before_centering": before[i]} for i in range(3)]).to_csv(
                       OUT / "C1_color_limits.csv", index=False)
    return centered, m


def c2(data, centered):
    _, _, thick, young, _, _ = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t = np.nanmean(thick[young], axis=0)
    pc2 = centered[:, 1]
    ok = np.isfinite(pc2) & np.isfinite(t)
    assert t.shape == (N,) and ok.sum() > 4000
    rho, _ = spearmanr(pc2[ok], t[ok])
    print("C2 thickness", t.shape, "nodes", ok.sum(), "rho", rho)
    pd.DataFrame({"node": np.arange(N)[ok], "pc2": pc2[ok], "thickness": t[ok]}).to_csv(
        OUT / "C2_pc2_thickness.csv", index=False)
    (OUT / "C2_summary.txt").write_text(f"rho={rho}\nn_nodes={ok.sum()}\n")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.colorbar(ax.hexbin(t[ok], pc2[ok], gridsize=45, mincnt=1, cmap="viridis"), ax=ax,
                 label="Nodes")
    ax.set(xlabel="Mean local thickness (mm)",
           ylabel="PC2 (outer − inner) score relative to cortical mean",
           title=f"Spearman ρ = {rho:.3f}; {ok.sum()} nodes")
    fig.tight_layout()
    fig.savefig(OUT / "C2_pc2_thickness_hexbin.png", dpi=200)
    plt.close(fig)


def c4():
    path = ROOT / "analysis_results/figure6_modeling/pca_n_notebook/figures/young_loo_z.npy"
    if not path.exists():
        print("C4 未找到", path)
        return
    z = np.load(path)
    print("C4 original z", z.shape)
    assert sorted(z.shape) == sorted((37, N, 3))
    z = z.transpose([z.shape.index(x) for x in (37, N, 3)])
    print("C4 aligned z", z.shape, "PC2 cache already flipped; SD sign invariant")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(z, axis=0, ddof=1)
    count = np.isfinite(z).sum(axis=0)
    sd[count < 20] = np.nan
    print("C4 sd", sd.shape, "n_obs", count.shape)
    assert sd.shape == count.shape == (N, 3)
    pd.DataFrame({"node": np.arange(N), **{f"pc{i+1}_sd": sd[:, i] for i in range(3)},
                  "n_obs": count.min(axis=1)}).to_csv(OUT / "C4_node_sd.csv", index=False)
    pd.DataFrame([{"pc": f"pc{i+1}", "median": np.nanmedian(sd[:, i]),
                   "q25": np.nanpercentile(sd[:, i], 25),
                   "q75": np.nanpercentile(sd[:, i], 75),
                   "fraction_abs_sd_minus_1_gt_0_2": np.nanmean(np.abs(sd[:, i] - 1) > .2)}
                  for i in range(3)]).to_csv(OUT / "C4_summary.csv", index=False)


def c5(data):
    _, _, _, _, u, _ = data
    base = ROOT / "analysis_results/normative_pcan/aging_T"
    mean_path = base / "a8_whole_cortex_trajectory_point.csv"
    teq_path = base / "a8_whole_cortex_trajectory_Teq_point.csv"
    depth_path = base / "a8_depth_trajectory_delta_young_point.csv"
    missing = [p for p in (mean_path, teq_path, depth_path) if not p.exists()]
    if missing:
        print("C5 未找到", *missing)
        return
    mu = pd.read_csv(mean_path)
    teq = pd.read_csv(teq_path)
    depth = pd.read_csv(depth_path)
    print("C5 whole-cortex mu", mu.shape, "saved node-wise T-equivalent cortex", teq.shape,
          "depth", depth.shape)
    assert mu.shape == teq.shape == depth.shape == (len(mu), 4)
    assert np.array_equal(mu.age, teq.age) and np.array_equal(mu.age, depth.age)
    young = mu.age.between(28, 49).to_numpy()
    assert young.any()
    before = {k: float(mu.loc[young, k].mean()) for k in ("PC1", "PC2", "PC3")}
    t_before = {k: float(teq.loc[young, k].mean()) for k in ("PC1", "PC2", "PC3")}
    d_before = {k: float(depth.loc[young, k].mean()) for k in ("outer", "middle", "inner")}
    rows = []
    for i, age in enumerate(mu.age):
        for j in range(3):
            k = f"PC{j+1}"
            rows.append({"age": age, "pc": k, "T_eq": teq.loc[i, k] - t_before[k]})
    pd.DataFrame(rows).to_csv(OUT / "C5_T_equivalent_curves.csv", index=False)
    pd.DataFrame([{"age": age, "band": band, "delta_logMD": depth.loc[i, band] - d_before[band]}
                  for i, age in enumerate(mu.age) for band in d_before]).to_csv(
                      OUT / "C5_depth_curves.csv", index=False)
    assert all(abs(np.mean([r["T_eq"] for r in rows if r["pc"] == k and 28 <= r["age"] <= 49]))
               < 1e-8 for k in t_before)
    assert 55 in mu.age.values and 75 in mu.age.values
    delta = {k: float(teq.loc[teq.age.eq(75), k].iloc[0] -
                      teq.loc[teq.age.eq(55), k].iloc[0]) for k in t_before}
    print("C5 pre-alignment mu", before, "depth", d_before, "55→75", delta)
    # Saved T-equivalent trajectory used node-wise young SD; use it in preference
    # to a cortex-average SD approximation.
    assert np.allclose(list(delta.values()), [.347, .217, .171], atol=.015)
    (OUT / "C5_baseline_note.txt").write_text(
        "A8 saved whole-cortex means used; full age x node x PC mu is unavailable.\n"
        "T equivalent uses saved node-wise normalized A8 trajectory, then subtracts its 28–49 grid mean.\n"
        "Covariates: CN mean thickness, sex average.\n"
        f"Pre-alignment raw PC means: {before}\nPre-alignment depth offsets: {d_before}\n"
        f"55-to-75 T-equivalent differences: {delta}\nYoung-grid centered checks: <1e-8.\n")


def c3(data):
    from analysis_results.figure6_modeling.task6 import load
    _, logmd, thick, _, _, _ = data
    raw = load(False)
    labels = raw["metadata"]["dk_label_name"].astype(str).to_numpy()
    hemi = raw["metadata"]["hemisphere"].astype(str).to_numpy()
    labels = np.array([f"{h}_{r}" for h, r in zip(hemi, labels)])
    print("C3 labels", labels.shape)
    assert labels.shape == (N,)
    x = thick
    y = logmd
    ok = np.isfinite(x[:, :, None]) & np.isfinite(y)
    count = ok.sum(axis=0)
    print("C3 raw", y.shape, "thickness", x.shape, "valid counts", count.shape)
    assert y.shape == (193, N, 21)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = np.where(ok, x[:, :, None], 0).sum(axis=0) / count
        ym = np.where(ok, y, 0).sum(axis=0) / count
        dx = np.where(ok, x[:, :, None] - xm, 0)
        dy = np.where(ok, y - ym, 0)
        vx = (dx * dx).sum(axis=0)
        beta = (dx * dy).sum(axis=0) / vx
        adj = np.where(ok & (count[None] >= 20) & (vx[None] > 0),
                       y - beta[None] * (x[:, :, None] - xm[None]), np.nan)
    print("C3 adjusted", adj.shape)
    assert adj.shape == y.shape
    test = np.isfinite(adj).sum(axis=0) >= 20
    assert np.nanmax(np.abs(np.nanmean(adj, axis=0)[test] - ym[test])) < 1e-10
    resid_cov = np.nansum((adj - ym[None]) * dx, axis=0)
    assert np.nanmax(np.abs(resid_cov[test] / vx[test])) < 1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t_node = np.nanmean(x, axis=0)
    q1, q2 = np.nanpercentile(t_node, [100/3, 200/3])
    group = np.where(t_node <= q1, "thin", np.where(t_node <= q2, "medium", "thick"))

    def profile(arr, nodes):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            per = np.nanmean(arr[:, nodes, :], axis=1)
            mean = np.nanmean(per, axis=0)
            se = np.nanstd(per, axis=0, ddof=1) / np.sqrt(np.isfinite(per).sum(axis=0))
        assert per.shape == (193, 21) and mean.shape == (21,)
        return mean, mean - 1.96*se, mean + 1.96*se

    tertile_rows = []
    for g in ("thin", "medium", "thick"):
        nodes = group == g
        print("C3 group", g, int(nodes.sum()))
        for version, arr in (("raw", y), ("adjusted", adj)):
            mean, lo, hi = profile(arr, nodes)
            tertile_rows.extend(dict(group=g, version=version, depth=d,
                                     mean=mean[d], ci_low=lo[d], ci_high=hi[d])
                                for d in range(21))
    pd.DataFrame(tertile_rows).to_csv(OUT / "C3_tertile_profiles.csv", index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"thin": "#2563a6", "medium": "#7b52a1", "thick": "#bd5b36"}
    for g in ("thin", "medium", "thick"):
        for version, arr in (("raw", y), ("adjusted", adj)):
            mean, lo, hi = profile(arr, group == g)
            ax.plot(np.arange(21)/20, mean, color=colors[g],
                    linestyle="-" if version == "raw" else "--",
                    label=f"{g}, {version}")
            ax.fill_between(np.arange(21)/20, lo, hi, color=colors[g], alpha=.08)
    ax.set(xlabel="Relative depth (0 = pial, 1 = white)", ylabel="log MD")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "C3_tertile_profiles.png", dpi=200)
    plt.close(fig)
    regions = sorted(set(labels))
    region_t = {r: float(np.nanmean(t_node[labels == r])) for r in regions}
    assert len(regions) == 68, f"Expected 68 DK regions, got {len(regions)}"
    quantiles = np.percentile(list(region_t.values()), [10, 50, 90])
    examples = [min(regions, key=lambda r: (abs(region_t[r] - q), r)) for q in quantiles]
    print("C3 example regions", examples)
    example_rows = []
    for region in examples:
        nodes = labels == region
        for version, arr in (("raw", y), ("adjusted", adj)):
            mean, lo, hi = profile(arr, nodes)
            example_rows.extend(dict(region=region, region_thickness=region_t[region],
                                     version=version, depth=d, mean=mean[d],
                                     ci_low=lo[d], ci_high=hi[d]) for d in range(21))
    pd.DataFrame(example_rows).to_csv(OUT / "C3_example_regions.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, region in zip(axs, examples):
        nodes = labels == region
        for version, arr in (("raw", y), ("adjusted", adj)):
            mean, lo, hi = profile(arr, nodes)
            ax.plot(np.arange(21)/20, mean,
                    linestyle="-" if version == "raw" else "--", label=version)
            ax.fill_between(np.arange(21)/20, lo, hi, alpha=.12)
        ax.set(title=region, xlabel="Relative depth")
    axs[0].set_ylabel("log MD")
    axs[-1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "C3_example_regions.png", dpi=200)
    plt.close(fig)
    (OUT / "C3_tertile_cutoffs.txt").write_text(
        f"q1={q1}\nq2={q2}\n" +
        "".join(f"{g}={(group == g).sum()}\n" for g in ("thin", "medium", "thick")) +
        "Adjustment was descriptive within the 193-person CN sample, not cross-validated. "
        "Use N1 results when available.\n")


def c6(data):
    print("C6 缺少已存 Z2 预测参数及 C3 示例区域，跳过；仓库有预测函数但需对应模型参数")


def c7(data):
    print("C7 缺少可核实的同一被试节点级 T/Z 对应文件，跳过")


def main():
    OUT.mkdir(exist_ok=True)
    c4()
    data = prepare()
    if data is None:
        return
    centered, _ = c1(data)
    c2(data, centered)
    c5(data)
    c3(data)
    c6(data)
    c7(data)


if __name__ == "__main__":
    main()
