"""Fig 6C rework: two-sample bootstrap for T-layer summaries and the Z-layer age slope.

Node-level mean T in older CN carries the young reference's own sampling error
(about 1/sqrt(37) in T units at every node), shared by all older participants.
Each bootstrap draw therefore resamples both samples with replacement:
- the 37 young CN: the reference (log MD ~ sex + thickness, centred, 5 mm,
  no variance correction) is refitted as M01u (main) and M01 (intercept pooled,
  R6), and every older CN is rescored;
- the 156 older CN: mean T uses the resampled participants, and the Z-layer
  model (log MD ~ age + sex + thickness, M01u type, 5 mm) is refitted to give
  the age slope (per decade, log MD).
Bandwidths are fixed at 5 mm (not reselected within draws), so all confidence
intervals are conditional on the 5 mm bandwidth.

The depth specificity of the age effect is the outer − inner difference of the
Z-layer age slope, computed inside each draw (whole cortex and per DK region;
BH-FDR over the 68 regions).

Outputs: depth-band means (all nodes equally weighted) and DK-region x band
means with percentile CIs and bootstrap p-values (two-sided, against 0;
BH-FDR over 68 regions x 3 bands within each quantity), node-level bootstrap SD
(noise-floor map), and surface-rendered maps.
"""
import argparse
import subprocess
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.task6 import load, predictive_scores
from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
SEED = 196
JOBS, DRAWS = 100, 100
BANDWIDTH = 5.0
BANDS = {**base.DEPTH_BANDS, "all": tuple(range(21))}
T_MODELS = {"M01u": False, "M01": True}
SURF = Path("/home/apps/freesurfer/subjects/fsaverage4/surf")


def weighted_mean(values, counts):
    """Participant-weighted mean over axis 0 ignoring NaN (participants x ...)."""
    finite = np.isfinite(values)
    num = np.tensordot(counts, np.where(finite, values, 0.), axes=(0, 0))
    den = np.tensordot(counts, finite.astype(float), axes=(0, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def band_node(node_depth):
    """nodes x depth -> nodes x band (nanmean over band depths)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.stack([np.nanmean(node_depth[..., list(d)], axis=-1) for d in BANDS.values()], axis=-1)


def region_means(node_band, regions, labels):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.stack([np.nanmean(node_band[regions == r], axis=0) for r in labels])


def draw(young_idx, old_counts, data, weights):
    """One bootstrap replicate: node x band mean T for each model and the age slope."""
    yy, yx = data["young_y"][young_idx], data["young_x"][young_idx]
    fit = task4.fit_profiles(yy, yx, "log", centered=True)
    cn = data["cn"]
    out = {}
    for name, pooled in T_MODELS.items():
        model = task4.pool_with_weights(fit, weights, pooled, "none")
        t = predictive_scores(model, data["y"][cn], data["x_t"][cn])
        out[name] = band_node(weighted_mean(t, old_counts))
    rows = np.repeat(np.arange(cn.sum()), old_counts)
    z_fit = task4.fit_profiles(data["y"][cn][rows], data["x_z"][cn][rows], "log", centered=True)
    z_fit = task4.pool_with_weights(z_fit, weights, False, "none")
    out["age_slope"] = band_node(z_fit.beta[..., 1])
    return out


def bootstrap_p(samples):
    """Two-sided bootstrap p-value against 0 (draws on axis 0)."""
    n = np.isfinite(samples).sum(0)
    low = (samples <= 0).sum(0) / n
    high = (samples >= 0).sum(0) / n
    return np.minimum(1, 2 * np.minimum(low, high))


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def run_job(job, data, weights, regions, labels, draws, out):
    rng = np.random.default_rng([SEED, job])
    n_young, n_old = len(data["young_y"]), int(data["cn"].sum())
    quantities = ("M01u", "M01", "age_slope")
    band = np.full((draws, len(quantities), len(BANDS)), np.nan)
    region = np.full((draws, len(quantities), len(labels), len(BANDS)), np.nan)
    node_sum = np.zeros((len(quantities), len(regions), len(BANDS)))
    node_sq, node_n = np.zeros_like(node_sum), np.zeros_like(node_sum)
    for d in range(draws):
        young_idx = rng.integers(n_young, size=n_young)
        old_counts = np.bincount(rng.integers(n_old, size=n_old), minlength=n_old)
        result = draw(young_idx, old_counts, data, weights)
        for q, name in enumerate(quantities):
            nb = result[name]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                band[d, q] = np.nanmean(nb, axis=0)
            region[d, q] = region_means(nb, regions, labels)
            ok = np.isfinite(nb)
            node_sum[q] += np.where(ok, nb, 0)
            node_sq[q] += np.where(ok, nb, 0) ** 2
            node_n[q] += ok
    tmp = out / f"{job:03d}.tmp.npz"
    np.savez_compressed(tmp, band=band, region=region, node_sum=node_sum, node_sq=node_sq, node_n=node_n)
    tmp.replace(out / f"{job:03d}.npz")


def surface_panel(fig, position, hemi, view, values, metadata, vmax, cmap, title, sequential=False):
    from nilearn import plotting
    import nibabel.freesurfer as fs
    mesh = str(SURF / f"{hemi}.inflated")
    sulc = fs.read_morph_data(SURF / f"{hemi}.sulc")
    data = np.full(len(sulc), np.nan)
    mask = metadata.hemisphere.eq(hemi).to_numpy()
    data[metadata.loc[mask, "ico_node_id"].to_numpy(int)] = values[mask]
    if sequential:                     # keep true zeros visible; non-cortex / missing stays masked
        data = np.where(np.isfinite(data), data + 1e-6, np.nan)
    ax = fig.add_subplot(*position, projection="3d")
    plotting.plot_surf_stat_map(mesh, np.nan_to_num(data), hemi="left" if hemi == "lh" else "right",
                                view=view, bg_map=sulc, cmap=cmap, vmax=vmax,
                                **({"vmin": 0., "symmetric_cbar": False, "threshold": 1e-9} if sequential
                                   else {"threshold": 1e-9}),
                                colorbar=False, axes=ax, figure=fig)
    ax.set_title(title, fontsize=7, loc="left" if "\n" in title and not title.startswith("\n") else "center")


def node_figure(path, panels, metadata):
    """panels: list of (row title, values, vmax, cmap[, vmin]); each row gets 4 views.

    With a fifth element (vmin, e.g. 0 for fractions) the scale is sequential
    [vmin, vmax] and zeros are drawn, not masked. The row title is printed once.
    """
    import matplotlib.pyplot as plt
    views = [("lh", "lateral"), ("lh", "medial"), ("rh", "lateral"), ("rh", "medial")]
    fig = plt.figure(figsize=(12, 2.6 * len(panels)))
    for i, (title, values, vmax, cmap, *rest) in enumerate(panels):
        vmin = rest[0] if rest else -vmax
        for j, (hemi, view) in enumerate(views):
            surface_panel(fig, (len(panels), 4, i * 4 + j + 1), hemi, view, values, metadata, vmax, cmap,
                          f"{title}\n{hemi} {view}" if j == 0 else f"\n{hemi} {view}", sequential=bool(rest))
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
        fig.colorbar(sm, ax=fig.axes[-4:], shrink=.6, pad=.01)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summarize(out, data, weights, regions, labels, metadata, n_jobs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shards = [np.load(out / "shards" / f"{j:03d}.npz") for j in range(n_jobs)]
    band = np.concatenate([s["band"] for s in shards])
    region = np.concatenate([s["region"] for s in shards])
    node_sum = sum(s["node_sum"] for s in shards)
    node_sq = sum(s["node_sq"] for s in shards)
    node_n = sum(s["node_n"] for s in shards)
    failed = int((~np.isfinite(band[:, :, -1])).any(axis=1).sum())
    point = draw(np.arange(len(data["young_y"])), np.ones(int(data["cn"].sum()), int), data, weights)
    quantities = ("M01u", "M01", "age_slope")
    band_rows, region_rows = [], []
    for q, name in enumerate(quantities):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            est_band = np.nanmean(point[name], axis=0)
        est_region = region_means(point[name], regions, labels)
        for b, bname in enumerate(BANDS):
            s = band[:, q, b]
            band_rows.append({"quantity": name, "band": bname, "estimate": est_band[b],
                              "ci_low": np.nanquantile(s, .025), "ci_high": np.nanquantile(s, .975),
                              "bootstrap_se": np.nanstd(s, ddof=1), "p_bootstrap": bootstrap_p(s),
                              "draws": int(np.isfinite(s).sum())})
        p = bootstrap_p(region[:, q])                         # regions x bands
        for b, bname in enumerate(BANDS):
            for r, label in enumerate(labels):
                s = region[:, q, r, b]
                region_rows.append({"quantity": name, "band": bname, "region": label,
                                    "nodes": int((regions == label).sum()), "estimate": est_region[r, b],
                                    "ci_low": np.nanquantile(s, .025), "ci_high": np.nanquantile(s, .975),
                                    "bootstrap_se": np.nanstd(s, ddof=1), "p_bootstrap": p[r, b]})
    # Outer - inner age-slope difference, computed within each draw.
    q, o, i = quantities.index("age_slope"), list(BANDS).index("outer"), list(BANDS).index("inner")
    diff_band = band[:, q, o] - band[:, q, i]
    est_diff = np.nanmean(point["age_slope"][:, o]) - np.nanmean(point["age_slope"][:, i])
    band_rows.append({"quantity": "age_slope", "band": "outer_minus_inner", "estimate": est_diff,
                      "ci_low": np.nanquantile(diff_band, .025), "ci_high": np.nanquantile(diff_band, .975),
                      "bootstrap_se": np.nanstd(diff_band, ddof=1), "p_bootstrap": bootstrap_p(diff_band),
                      "draws": int(np.isfinite(diff_band).sum())})
    diff_region = region[:, q, :, o] - region[:, q, :, i]
    est_region_diff = region_means(point["age_slope"], regions, labels)
    est_region_diff = est_region_diff[:, o] - est_region_diff[:, i]
    p_diff = bootstrap_p(diff_region)
    diff_df = pd.DataFrame({
        "region": labels, "nodes": [int((regions == r).sum()) for r in labels],
        "estimate": est_region_diff, "ci_low": np.nanquantile(diff_region, .025, axis=0),
        "ci_high": np.nanquantile(diff_region, .975, axis=0),
        "bootstrap_se": np.nanstd(diff_region, axis=0, ddof=1), "p_bootstrap": p_diff,
        "q_fdr": bh(p_diff)})
    diff_df["fdr_0.05"] = diff_df.q_fdr < .05
    diff_df.to_csv(out / "age_slope_outer_minus_inner_regions.csv", index=False)
    bands_df = pd.DataFrame(band_rows)
    bands_df.to_csv(out / "band_summary.csv", index=False)
    regions_df = pd.DataFrame(region_rows)
    regions_df["q_fdr"] = np.nan
    family = ~regions_df.band.eq("all")
    for name in quantities:
        sel = family & regions_df.quantity.eq(name)
        regions_df.loc[sel, "q_fdr"] = bh(regions_df.loc[sel, "p_bootstrap"].to_numpy())
    regions_df["fdr_0.05"] = regions_df.q_fdr < .05
    regions_df.to_csv(out / "region_summary.csv", index=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        node_sd = np.sqrt((node_sq - node_sum ** 2 / node_n) / (node_n - 1))
    nodes = metadata[["node_index", "hemisphere", "ico_node_id", "dk_label_name"]].copy()
    for q, name in enumerate(quantities):
        for b, bname in enumerate(BANDS):
            nodes[f"{name}_{bname}_estimate"] = point[name][:, b]
            nodes[f"{name}_{bname}_bootstrap_sd"] = node_sd[q, :, b]
    nodes.to_csv(out / "node_noise_floor.csv", index=False)
    noise = {name: {bname: float(np.nanmedian(node_sd[q, :, b])) for b, bname in enumerate(BANDS)}
             for q, name in enumerate(quantities)}

    # Depth-band summary figure.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    order = [b for b in BANDS if b != "all"] + ["all"]
    for k, name in enumerate(("M01u", "M01")):
        g = bands_df[bands_df.quantity.eq(name)].set_index("band").loc[order]
        xs = np.arange(len(order)) + (k - .5) * .3
        axes[0].errorbar(xs, g.estimate, [g.estimate - g.ci_low, g.ci_high - g.estimate], fmt="o", capsize=3,
                         label=name)
    axes[0].axhline(0, color=".5", lw=.8)
    axes[0].set(xticks=range(len(order)), xticklabels=order, ylabel="mean T, older CN (95% CI)",
                title="T layer by depth band\n(two-sample bootstrap: young and older resampled)")
    axes[0].legend()
    g = bands_df[bands_df.quantity.eq("age_slope")].set_index("band").loc[order]
    pct = lambda v: 100 * (np.exp(v) - 1)
    axes[1].errorbar(range(len(order)), pct(g.estimate), [pct(g.estimate) - pct(g.ci_low),
                     pct(g.ci_high) - pct(g.estimate)], fmt="o", capsize=3, color="C2")
    axes[1].axhline(0, color=".5", lw=.8)
    axes[1].set(xticks=range(len(order)), xticklabels=order, ylabel="MD change per decade, % (95% CI)",
                title="Z-layer age slope in older CN\n(M01u type, 5 mm; participant bootstrap)")
    fig.savefig(out / "fig6c_band_summary.png", dpi=160)
    plt.close(fig)

    # Region maps (M01u T and age slope); non-FDR regions set to 0 (background).
    panels = []
    for name, label, scale in (("M01u", "mean T (FDR regions)", 1.), ("age_slope", "age slope %/decade (FDR regions)", None)):
        for bname in base.DEPTH_BANDS:
            g = regions_df[regions_df.quantity.eq(name) & regions_df.band.eq(bname)].set_index("region")
            value = np.where(g["fdr_0.05"], g.estimate, 0.)
            if name == "age_slope":
                value = 100 * (np.exp(value) - 1)
            node_values = pd.Series(value, index=g.index).reindex(region_label(metadata)).to_numpy()
            vmax = np.nanmax(np.abs(node_values)) or 1.
            panels.append((f"{bname}: {label}", node_values, vmax, "coolwarm"))
    node_figure(out / "fig6c_region_maps.png", panels, metadata)

    # Node maps for M01u: estimate, noise floor, ratio.
    panels = []
    for b, bname in enumerate(BANDS):
        if bname == "all":
            continue
        est, sd = point["M01u"][:, b], node_sd[0, :, b]
        panels += [(f"{bname}: node mean T", est, np.nanquantile(np.abs(est), .98), "coolwarm"),
                   (f"{bname}: bootstrap SD (noise floor)", sd, np.nanquantile(sd, .98), "viridis"),
                   (f"{bname}: mean / SD", est / sd, 3., "coolwarm")]
    node_figure(out / "fig6c_node_maps.png", panels, metadata)
    return {"failed_draws": failed, "median_node_bootstrap_sd": noise}


def region_label(metadata):
    return (metadata.hemisphere + "_" + metadata.dk_label_name).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--job", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    data = load(smoke)
    metadata = data["metadata"]
    regions = region_label(metadata)
    labels = np.array(sorted(set(regions)))
    weights = task4.kernel_weights(data["graph"], BANDWIDTH, data["nodes"])[:, data["nodes"]]
    out = ROOT / ("fig6c_bootstrap_smoke" if smoke else "fig6c_bootstrap")
    (out / "shards").mkdir(parents=True, exist_ok=True)
    n_jobs, draws = (2, 3) if smoke else (JOBS, DRAWS)
    if smoke:
        for job in range(n_jobs):
            run_job(job, data, weights, regions, labels, draws, out / "shards")
    elif not args.summarize:
        if args.job is None or not 0 <= args.job < JOBS:
            parser.error(f"Full runs need --job 0 through {JOBS - 1}")
        run_job(args.job, data, weights, regions, labels, draws, out / "shards")
        return
    info = summarize(out, data, weights, regions, labels, metadata, n_jobs)
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "inputs": [{"path": str(p), "sha256": base.sha256(p)} for p in dict.fromkeys(data["paths"])],
        "parameters": {"mode": args.mode, "draws": n_jobs * draws, "seed": SEED, "bandwidth_mm": BANDWIDTH,
                       "t_models": T_MODELS, "variance_correction": "none",
                       "fdr_family": "68 DK regions x 3 depth bands, within each quantity (BH); "
                                     "outer-inner age-slope difference: 68 regions (BH)",
                       "ci_condition": "all CIs conditional on the fixed 5 mm bandwidth",
                       "band_mean": "nodes equally weighted", "regions": len(labels)},
        **info,
        "environment": {p: version(p) for p in ("numpy", "pandas", "scipy", "nilearn", "matplotlib")},
        "started_utc_epoch": started, "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
