"""Summarize all preregistered A8 bootstrap replicates after array completion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from analysis_results.figure6_modeling import task4, task6, v4z
from analysis_results.normative_pcan.aging_T.run_a8_bootstrap import SEED

MIN_YOUNG = 4   # A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md


def support_flags() -> np.ndarray:
    """(draws, nodes) True where the draw has < MIN_YOUNG distinct young participants with usable data at the node."""
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c["y"], "log")
    usable = np.isfinite(ly).all(-1) & np.isfinite(c["thick"])
    young = np.flatnonzero(~c["older"])
    flags = np.empty((N_DRAWS, usable.shape[1]), bool)
    for draw in range(N_DRAWS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, draw]))
        ys = np.unique(rng.choice(young, len(young), replace=True))  # same first draw as run_a8_bootstrap
        flags[draw] = usable[ys].sum(axis=0) < MIN_YOUNG
    return flags

ROOT = Path(__file__).resolve().parent
DRAW_DIR = ROOT / "a8_bootstrap"
N_DRAWS = 2000


def main() -> None:
    paths = [DRAW_DIR / f"draw_{i:04d}.npz" for i in range(N_DRAWS)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise RuntimeError(f"A8 bootstrap incomplete: {len(missing)} missing; first={missing[0]}")
    node = np.empty((N_DRAWS, 4687, 3), dtype="f4")
    region = np.empty((N_DRAWS, 68, 3), dtype="f4")
    trajectory = np.empty((N_DRAWS, 101, 3), dtype="f4")
    depth = np.empty((N_DRAWS, 101, 3), dtype="f4")
    names = ages = None
    sd_fallback_cells = 0
    sd_fallback_draws = 0
    delta_fallback_cells = 0
    delta_fallback_draws = 0
    for i, path in enumerate(paths):
        with np.load(path) as data:
            if int(data["draw"]) != i:
                raise RuntimeError(f"Wrong draw ID in {path}")
            node[i] = data["delta_teq"]
            region[i] = data["region_teq"]
            trajectory[i] = data["trajectory"]
            depth[i] = data["depth_bands"]
            fallback = int(data["n_sd_fallback"]) if "n_sd_fallback" in data else 0
            sd_fallback_cells += fallback
            sd_fallback_draws += int(fallback > 0)
            delta_fallback = int(data["n_delta_fallback"]) if "n_delta_fallback" in data else 0
            delta_fallback_cells += delta_fallback
            delta_fallback_draws += int(delta_fallback > 0)
            if i == 0:
                names, ages = data["region_names"].copy(), data["ages"].copy()
            elif not (np.array_equal(names, data["region_names"]) and
                      np.allclose(ages, data["ages"], atol=1e-5)):
                raise RuntimeError(f"Region labels or ages differ in {path}")
    if not all(np.isfinite(x).all() for x in (node, region, trajectory, depth)):
        raise RuntimeError("Nonfinite A8 bootstrap replicate detected")

    meta = task6.load(False)["metadata"]
    labels = meta["hemisphere"].astype(str) + "_" + meta["dk_label_name"].astype(str)
    # Amendment 3: cells with too little young support are missing; regions recomputed in affected draws.
    flags = support_flags()
    node = node.astype("f8")
    node[flags] = np.nan
    lab = labels.to_numpy()
    for draw in np.flatnonzero(flags.any(axis=1)):
        region[draw] = np.stack([np.nanmean(node[draw][lab == name], axis=0) for name in names])
    if not np.isfinite(region).all():
        raise RuntimeError("Region without supported nodes in some draw")
    point = pd.read_csv(ROOT / "a8_node_delta_point.csv")
    point_node = point[[f"PC{j}_delta_T_equivalent" for j in range(1, 4)]].to_numpy()
    point_region = np.stack([np.nanmean(point_node[labels.eq(name).to_numpy()], axis=0)
                             for name in names])

    node_low, node_high = np.nanpercentile(node, [2.5, 97.5], axis=0)
    node_sd = np.nanstd(node, axis=0, ddof=1)
    node_table = pd.DataFrame({"node_position": np.arange(4687)})
    for j in range(3):
        prefix = f"PC{j+1}"
        node_table[f"{prefix}_delta_T_equivalent"] = point_node[:, j]
        node_table[f"{prefix}_ci95_low"] = node_low[:, j]
        node_table[f"{prefix}_ci95_high"] = node_high[:, j]
        node_table[f"{prefix}_bootstrap_sd"] = node_sd[:, j]
        node_table[f"{prefix}_n_draws_used"] = (~flags).sum(axis=0)
    node_table.to_csv(ROOT / "a8_node_delta_bootstrap.csv", index=False)

    reg_low, reg_high = np.percentile(region, [2.5, 97.5], axis=0)
    lower_tail = (np.sum(region <= 0, axis=0) + 1) / (N_DRAWS + 1)
    upper_tail = (np.sum(region >= 0, axis=0) + 1) / (N_DRAWS + 1)
    p = np.minimum(1, 2 * np.minimum(lower_tail, upper_tail))
    q = multipletests(p.ravel(), method="fdr_bh")[1].reshape(68, 3)
    rows = []
    for i, name in enumerate(names):
        for j in range(3):
            rows.append({"region": name, "pc": j + 1, "delta_T_equivalent": point_region[i, j],
                         "ci95_low": reg_low[i, j], "ci95_high": reg_high[i, j],
                         "p_bootstrap_two_sided": p[i, j], "q_BH_204": q[i, j],
                         "significant_q05": bool(q[i, j] < .05)})
    pd.DataFrame(rows).to_csv(ROOT / "a8_dk68_inference.csv", index=False)

    whole_point = pd.read_csv(ROOT / "a8_whole_cortex_trajectory_point.csv")
    depth_point = pd.read_csv(ROOT / "a8_depth_trajectory_point.csv")
    if not (np.allclose(whole_point.age, ages, atol=1e-4) and
            np.allclose(depth_point.age, ages, atol=1e-4)):
        raise RuntimeError("Point and bootstrap age grids differ")
    for key, values, original, columns in [
        ("a8_whole_cortex_trajectory_bootstrap.csv", trajectory, whole_point, ("PC1", "PC2", "PC3")),
        ("a8_depth_trajectory_bootstrap.csv", depth, depth_point, ("outer", "middle", "inner")),
    ]:
        low, high = np.percentile(values, [2.5, 97.5], axis=0)
        table = pd.DataFrame({"age": ages})
        for j, col in enumerate(columns):
            table[col] = original[col].to_numpy()
            table[f"{col}_ci95_low"] = low[:, j]
            table[f"{col}_ci95_high"] = high[:, j]
        table.to_csv(ROOT / key, index=False)
    (ROOT / "a8_bootstrap_metadata.json").write_text(json.dumps({
        "status": "complete", "n_replicates": N_DRAWS, "seed": 20261206,
        "n_young": 37, "n_older": 156, "n_cn": 193,
        "pc2_convention": "positive means higher MD in outer than inner cortex",
        "ci": "percentile 95%", "p": "two-sided bootstrap tail with +1 correction",
        "multiple_testing": "BH-FDR across 68 DK regions x 3 PCs",
        "node_sd_median_by_pc": np.median(node_sd, axis=0).tolist(),
        "n_dk_significant_q05_by_pc": [int(np.sum(q[:, j] < .05)) for j in range(3)],
        "source": "run_a8_bootstrap.py",
        "sd_fallback_amendment": "A8_BOOTSTRAP_SD_AMENDMENT_2026-12-05.md",
        "n_draws_with_original_young_sd_fallback": sd_fallback_draws,
        "n_node_pc_cells_with_original_young_sd_fallback": sd_fallback_cells,
        "n_draws_with_full_CN_delta_fallback": delta_fallback_draws,
        "n_node_pc_cells_with_full_CN_delta_fallback": delta_fallback_cells,
        "support_rule_amendment": "A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md",
        "support_rule_min_distinct_young": MIN_YOUNG,
        "n_node_draw_cells_set_missing": int(flags.sum()),
        "n_draws_with_missing_cells": int(flags.any(axis=1).sum()),
        "n_nodes_with_missing_cells": int(flags.any(axis=0).sum()),
        "whole_cortex_delta_T_equivalent_ci95": np.nanpercentile(np.nanmean(node, axis=1), [2.5, 97.5], axis=0).T.tolist(),
    }, indent=2) + "\n")
    print("A8 bootstrap summary complete", flush=True)


if __name__ == "__main__":
    main()
