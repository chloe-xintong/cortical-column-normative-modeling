"""Protocol-effect diagnostic in the reference samples only (no patient data).

Per node x depth, unpooled OLS on log MD:
  young CN (n = 37):  log MD ~ protocol (P1 vs P2) + sex + thickness
  older CN (n = 155): log MD ~ protocol + age + sex + thickness   (D0267, P4, excluded)
P1: echo spacing 0.233 ms / readout 0.119 s (2024-04 onward); P2: 0.149 ms /
0.076 s (2022-07 to 2024-03). Positive effect = higher log MD under P1.

Per position: protocol coefficient (log MD difference), effect size
(coefficient / residual SD), the within-protocol residual SD ratio (P1 / P2),
and in older CN the age-equivalent years (coefficient / age slope per year).
Band summaries: median and quartiles across positions; age-equivalent years
as the ratio of band-mean coefficients (positionwise ratios are unstable where
the age slope is near zero). Bootstrap (--job): participants resampled with
replacement within each sample, band summaries per draw.
"""
import argparse
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.task4_nested import inputs as young_inputs
from analysis_results.figure6_modeling.task6 import load
from analysis_results.figure6_new import run_young_reference as base

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
EXCLUDE = {"D0029", "D0267"}
BANDS = {**base.DEPTH_BANDS, "all": tuple(range(21))}
JOBS, DRAWS, SEED = 20, 50, 196


def protocols():
    t = pd.read_csv(ROOT / "pre_fig7_checks/dwi_protocol_by_participant.csv", dtype={"subject_id": str})
    return t.set_index("subject_id").protocol


def samples(smoke):
    data = load(smoke)
    proto = protocols()
    young_ids = data["young_ids"]
    cn = data["cn"]
    old_ids = data["targets"].subject_id.to_numpy(str)[cn]
    out = {}
    for name, ids, y, x in (("young", young_ids, data["young_y"], data["young_x"]),
                            ("older", old_ids, data["y"][cn], data["x_z"][cn])):
        p = proto.reindex(ids).to_numpy()
        keep = ~np.isin(ids, list(EXCLUDE)) & np.isin(p, ["P1", "P2"])
        indicator = (p[keep] == "P1").astype(float)
        x = x[keep]
        design = np.concatenate([x[..., :1], np.broadcast_to(indicator[:, None, None], x[..., :1].shape),
                                 x[..., 1:]], axis=-1)          # 1, P1, [age], sex, thickness
        out[name] = {"ids": ids[keep], "y": np.log(np.where(y[keep] > 0, y[keep], np.nan)),
                     "x": design, "p1": indicator.astype(bool)}
    return out, data


def fit(y, x):
    """Vectorised OLS per node and depth with node-specific design; complete rows per node.

    Returns coefficients (nodes, depth, p), residual SD and within-protocol residual SDs.
    """
    n, nodes, depths = y.shape
    p = x.shape[-1]
    beta = np.full((nodes, depths, p), np.nan)
    sd = np.full((nodes, depths), np.nan)
    sd_p1 = np.full((nodes, depths), np.nan)
    sd_p2 = np.full((nodes, depths), np.nan)
    for node in range(nodes):
        yn, xn = y[:, node], x[:, node]
        rows = np.isfinite(yn).all(axis=1) & np.isfinite(xn).all(axis=1)
        if rows.sum() <= p + 2:
            continue
        xx, yy = xn[rows], yn[rows]
        if np.linalg.matrix_rank(xx) < p:
            continue
        coef, *_ = np.linalg.lstsq(xx, yy, rcond=None)
        res = yy - xx @ coef
        beta[node] = coef.T
        sd[node] = np.sqrt((res ** 2).sum(0) / (rows.sum() - p))
        p1 = xx[:, 1] == 1
        sd_p1[node] = res[p1].std(axis=0, ddof=1)
        sd_p2[node] = res[~p1].std(axis=0, ddof=1)
    return beta, sd, sd_p1, sd_p2


def position_stats(sample, older):
    beta, sd, sd1, sd2 = fit(sample["y"], sample["x"])
    stats = {"diff": beta[..., 1], "effect_size": beta[..., 1] / sd, "sd_ratio": sd1 / sd2}
    if older:
        stats["age_per_year"] = beta[..., 2] / 10          # design uses (age - 60) / 10
    return stats


def band_summary(stats, older):
    rows = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for band, depths in BANDS.items():
            d = list(depths)
            for key in ("diff", "effect_size", "sd_ratio"):
                v = stats[key][:, d].ravel()
                v = v[np.isfinite(v)]
                rows[(band, key, "median")] = np.median(v)
                rows[(band, key, "q25")] = np.quantile(v, .25)
                rows[(band, key, "q75")] = np.quantile(v, .75)
                rows[(band, key, "mean")] = v.mean()
            rows[(band, "pct_diff", "median")] = 100 * (np.exp(rows[(band, "diff", "median")]) - 1)
            if older:
                age = np.nanmean(stats["age_per_year"][:, d])
                rows[(band, "age_slope_per_year", "mean")] = age
                rows[(band, "age_equivalent_years", "ratio_of_means")] = np.nanmean(stats["diff"][:, d]) / age
    return pd.Series(rows)


def node_band(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.stack([np.nanmean(values[:, list(d)], axis=1) for d in base.DEPTH_BANDS.values()], axis=1)


def resample(sample, idx):
    return {k: (v[idx] if k in ("y", "x", "p1", "ids") else v) for k, v in sample.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--job", type=int, help="bootstrap job 0..19 (full) ")
    parser.add_argument("--summarize-bootstrap", action="store_true")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    out = ROOT / ("protocol_effect_smoke" if smoke else "protocol_effect")
    (out / "bootstrap").mkdir(parents=True, exist_ok=True)
    data_samples, data = samples(smoke)
    if args.summarize_bootstrap:
        draws = pd.concat([pd.read_pickle(out / "bootstrap" / f"{j:02d}.pkl") for j in range(JOBS)])
        point = pd.read_csv(out / "band_summary.csv")
        ci = draws.groupby(["sample", "band", "quantity", "statistic"]).value.quantile([.025, .975]).unstack()
        ci.columns = ["ci_low", "ci_high"]
        point.merge(ci.reset_index(), on=["sample", "band", "quantity", "statistic"], how="left").to_csv(
            out / "band_summary_with_ci.csv", index=False)
        return
    if args.job is not None:
        rng = np.random.default_rng([SEED, args.job])
        rows = []
        for d in range(2 if smoke else DRAWS):
            for name, s in data_samples.items():
                idx = rng.integers(len(s["ids"]), size=len(s["ids"]))
                summary = band_summary(position_stats(resample(s, idx), name == "older"), name == "older")
                rows.extend((args.job, d, name, *k, v) for k, v in summary.items())
        pd.DataFrame(rows, columns=["job", "draw", "sample", "band", "quantity", "statistic", "value"]).to_pickle(
            out / "bootstrap" / f"{args.job:02d}.pkl")
        return
    tables, maps = [], {}
    counts = {}
    for name, s in data_samples.items():
        stats = position_stats(s, name == "older")
        summary = band_summary(stats, name == "older")
        tables.append(summary.rename("value").rename_axis(["band", "quantity", "statistic"]).reset_index()
                      .assign(sample=name))
        maps[name] = node_band(stats["effect_size"])
        counts[name] = {"n": int(len(s["ids"])), "P1": int(s["p1"].sum()), "P2": int((~s["p1"]).sum())}
        np.save(out / f"position_effect_size_{name}.npy", stats["effect_size"].astype(np.float32))
    table = pd.concat(tables)[["sample", "band", "quantity", "statistic", "value"]]
    table.to_csv(out / "band_summary.csv", index=False)
    meta = data["metadata"][["node_index", "hemisphere", "ico_node_id", "dk_label_name"]].copy()
    for name, m in maps.items():
        for b, band in enumerate(base.DEPTH_BANDS):
            meta[f"effect_size_{name}_{band}"] = m[:, b]
    meta.to_csv(out / "node_band_effect_size.csv", index=False)
    if not smoke:
        import matplotlib
        matplotlib.use("Agg")
        from analysis_results.figure6_modeling.fig6c_bootstrap import node_figure
        vmax = np.nanquantile(np.abs(np.concatenate([m.ravel() for m in maps.values()])), .98)
        panels = [(f"{name} | {band}: protocol effect (SD units, P1 − P2)", maps[name][:, b], vmax, "coolwarm")
                  for name in maps for b, band in enumerate(base.DEPTH_BANDS)]
        node_figure(out / "protocol_effect_size_maps.png", panels, data["metadata"])
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)), "counts": counts, "excluded": sorted(EXCLUDE),
        "models": {"young": "log MD ~ P1 + sex + thickness", "older": "log MD ~ P1 + age + sex + thickness"},
        "pooling": "none (unpooled OLS)", "reads_patients": False,
        "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
