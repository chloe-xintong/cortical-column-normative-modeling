"""SS-E1: ico4 patch-mean log-MD features (196 CN, spatial_scale_unified order).

Partition: reused geodesic Voronoi membership from
figure5/supplement/patch_test (fsaverage white, Dijkstra, centres = 4,687
retained ico4 nodes, masked vertices only). Value per subject x patch x depth:
nanmean(log MD) over valid vertices (in_analysis_mask & column_valid); NaN if
fewer than max(5, 25% of the patch size) valid vertices.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "analysis_results/exploratory_ico4_patch"
sys.path.insert(0, str(REPO / "analysis_results/figure5/supplement/patch_test/scripts"))
from build_ico4_patch_mean_features import build_membership  # noqa: E402

PROFILES = Path("/mnt/newStor/paros/paros_WORK/xintong/results/fsaverage_result/columns")
TEMPLATE = Path("/home/apps/freesurfer/subjects/fsaverage")
NODES = Path("/mnt/newStor/paros/paros_WORK/xintong/result/cortical_trajectory_analysis/analysis_results/"
             "figure6/ico4_warped_m2_186/ico4_node_metadata.csv")
COHORT = REPO / "analysis_results/representation_step1/outputs/inputs/cohort.csv"
ICO4 = Path("/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs/features/matrices/X_ico4_md.npy")
N_FULL, MIN_N, MIN_FRAC = 163842, 5, 0.25


def patch_mean(logmd, valid, membership, size):
    """logmd (N_FULL, 21); valid (N_FULL,) bool; membership (patches, N_FULL) 0/1; size (patches,)."""
    ok = valid[:, None] & np.isfinite(logmd)
    s = membership @ np.where(ok, logmd, 0.)
    n = membership @ ok.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n
    m[(n < MIN_N) | (n < MIN_FRAC * size[:, None])] = np.nan
    return m, n


def load_profile(subject, hemi):
    with np.load(PROFILES / subject / "profiles" / f"{subject}_{hemi}_md_profiles.npz") as z:
        p = z["profiles"].astype(float)
        valid = z["in_analysis_mask"].astype(bool) & z["column_valid"].astype(bool)
        labels = z["template_label_name"].astype(str)
    with np.errstate(invalid="ignore", divide="ignore"):
        lp = np.log(np.where(p > 0, p, np.nan))
    return lp, valid, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = ap.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    out = OUT / ("smoke" if smoke else "features")
    out.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv(NODES)
    cohort = pd.read_csv(COHORT, dtype={"subject_id": str})
    hemis = ("lh",) if smoke else ("lh", "rh")
    subjects = cohort.subject_id.iloc[:5] if smoke else cohort.subject_id
    per_hemi, _, patches = build_membership(TEMPLATE, nodes)
    checks, summary, mats = {}, [], {}
    for hemi in hemis:
        h = per_hemi[hemi]
        M = h["membership"].astype(np.float64).tocsr()
        size = h["patch_counts"].astype(float)
        mask = h["analysis_mask"]
        owners_all = np.full(N_FULL, -1)
        owners_all[h["valid_vertices"]] = h["owners"]
        # Test 1 (coverage): each masked vertex in exactly one patch, sizes sum to masked count
        col = np.asarray(M.sum(0)).ravel()
        checks[f"{hemi}_each_masked_vertex_once"] = bool(np.all(col[mask] == 1) and np.all(col[~mask] == 0))
        checks[f"{hemi}_sizes_sum_masked"] = bool(size.sum() == mask.sum())
        centers = h["centers"]
        C = csr_matrix((np.ones(len(centers)), (np.arange(len(centers)), centers)), shape=M.shape)
        _, _, labels = load_profile(subjects.iloc[0], hemi)
        purity = []
        for k in range(len(centers)):
            lab = labels[h["valid_vertices"][h["owners"] == k]]
            purity.append(pd.Series(lab).value_counts(normalize=True).iloc[0])
        nodes_h = nodes[nodes.hemisphere == hemi]
        summary.append(pd.DataFrame({"hemisphere": hemi, "node_index": nodes_h.node_index.to_numpy(),
                                     "n_vertices": size.astype(int), "dk_purity": purity}))
        x = np.full((len(subjects), len(centers), 21), np.nan)
        maxdiff, glob = 0., 0.
        ico4 = np.load(ICO4, mmap_mode="r")
        for i, s in enumerate(subjects):
            lp, valid, _ = load_profile(s, hemi)
            x[i], n = patch_mean(lp, valid, M, size)
            if i < 5:   # Test 2 (centre-only = point sample) and test 4 (global consistency)
                row = int(cohort.row_index.iloc[i])
                ref = np.asarray(ico4[row]).reshape(-1, 21)[nodes_h.node_index.to_numpy()]
                with np.errstate(invalid="ignore", divide="ignore"):
                    ref = np.log(np.where(ref > 0, ref, np.nan))
                # X_ico4_md is float32: compare on the float32-rounded MD (test 2 tolerance 1e-10)
                with np.load(PROFILES / s / "profiles" / f"{s}_{hemi}_md_profiles.npz") as z:
                    cmd = z["profiles"][centers].astype(np.float32).astype(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    cen = np.where(valid[centers, None] & np.isfinite(lp[centers]), np.log(np.where(cmd > 0, cmd, np.nan)), np.nan)
                both = np.isfinite(ref) & np.isfinite(cen)
                maxdiff = max(maxdiff, float(np.abs(ref[both] - cen[both]).max()))
                checks.setdefault(f"{hemi}_centre_missing_pattern_equal", True)
                checks[f"{hemi}_centre_missing_pattern_equal"] &= bool(np.array_equal(np.isfinite(ref), np.isfinite(cen)))
                ok = valid[:, None] & np.isfinite(lp)
                s_all, n_all = np.where(ok, lp, 0).sum(0), ok.sum(0)
                ss, nn = M @ np.where(ok, lp, 0.), M @ ok.astype(float)
                glob = max(glob, float(np.max(np.abs(ss.sum(0) / nn.sum(0) - s_all / n_all) / np.abs(s_all / n_all))))
        checks[f"{hemi}_centre_vs_X_ico4_md_log_maxdiff"] = maxdiff
        checks[f"{hemi}_global_weighted_rel_diff"] = glob
        mats[hemi] = x
        print(hemi, checks, flush=True)
    x = np.concatenate([mats[h] for h in hemis], axis=1)
    np.save(out / "X_ico4_patchmean_log.npy", x.reshape(len(subjects), -1))
    summ = pd.concat(summary, ignore_index=True)
    summ.to_csv(out / "patch_summary.csv", index=False)
    nan = pd.DataFrame({"subject_id": subjects.to_numpy(), "nan_fraction": np.isnan(x).mean((1, 2))})
    nan.to_csv(out / "nan_fraction_by_subject.csv", index=False)
    for hemi in hemis:
        h = per_hemi[hemi]
        np.savez_compressed(out / f"patch_assignment_{hemi}.npz", valid_vertices=h["valid_vertices"],
                            owners=h["owners"], centers=h["centers"], patch_counts=h["patch_counts"])
    meta = {"git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "partition": "reused geodesic Voronoi (fsaverage white, retained ico4 centres, masked vertices)",
            "n_subjects": int(len(subjects)), "hemispheres": list(hemis), "checks": checks,
            "nan_fraction_overall": float(np.isnan(x).mean()),
            "patch_size_median": float(summ.n_vertices.median()), "patch_size_min": int(summ.n_vertices.min()),
            "patch_size_max": int(summ.n_vertices.max()), "dk_purity_median": float(summ.dk_purity.median()),
            "dk_purity_q10": float(summ.dk_purity.quantile(.1)),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_seconds": time.time() - started}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
