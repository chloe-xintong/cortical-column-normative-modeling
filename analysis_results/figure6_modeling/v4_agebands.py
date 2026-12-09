"""V4-agebands: M01u age-band checks in older CN (preregistered 2026-12-02).

B1  Z-layer (5-fold OOF, 156 older CN) calibration per age band x depth band.
B2  T-layer scale in older CN: per position SD within age band after removing
    the age-band position mean; median / IQR over positions of each depth band.
B3  Age slope within the young reference (37 CN, 28-49): per position, LOO
    log-MD residual of M01u (5 mm, no age term) regressed on age; band mean
    slope per decade with participant bootstrap. Comparator: older-CN log-MD
    residual from the full young M01u prediction (same units), plus the older-CN
    T-on-age slope. Ratio = young / older (log-MD units).
"""
import argparse
import hashlib
import json
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.task6 import T_BANDWIDTH, load
from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
T6 = ROOT / "task6"
AGE_BANDS = {"50-59": (50, 59), "60-69": (60, 69), "70-78": (70, 78)}
DEPTH_BANDS = base.DEPTH_BANDS                           # outer 0-6, middle 7-13, inner 14-20
COVER = (0.935, 0.970)
TAIL = (0.010, 0.040)
ANCHOR_RATIO = 0.5
SEED, DRAWS = 196, 10_000


def age_band(age):
    for name, (lo, hi) in AGE_BANDS.items():
        if lo <= age <= hi:
            return name
    raise ValueError(f"age {age} outside 50-78")


def b1(z, ages):
    rows, summary = [], []
    bands = np.array([age_band(a) for a in ages])
    for ab in AGE_BANDS:
        sel = bands == ab
        v_all = z[sel].ravel()
        v_all = v_all[np.isfinite(v_all)]
        summary.append({"age_band": ab, "n_participants": int(sel.sum()), "z_mean": v_all.mean(),
                        "z_sd": v_all.std(ddof=1)})
        for db, d in DEPTH_BANDS.items():
            v = z[sel][:, :, list(d)].ravel()
            v = v[np.isfinite(v)]
            cover, upper, lower = np.mean(np.abs(v) <= 2), np.mean(v > 2), np.mean(v < -2)
            rows.append({"age_band": ab, "depth_band": db, "n_participants": int(sel.sum()), "n_values": len(v),
                         "coverage_pm2": cover, "upper_tail": upper, "lower_tail": lower,
                         "calibrated": bool(COVER[0] <= cover <= COVER[1] and TAIL[0] <= upper <= TAIL[1]
                                            and TAIL[0] <= lower <= TAIL[1])})
    return pd.DataFrame(rows), pd.DataFrame(summary)


def b2(t, ages):
    rows = []
    bands = np.array([age_band(a) for a in ages])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for ab in AGE_BANDS:
            tb = t[bands == ab]
            sd = np.nanstd(tb - np.nanmean(tb, axis=0), axis=0, ddof=1)         # nodes x depths
            for db, d in DEPTH_BANDS.items():
                s = sd[:, list(d)].ravel()
                s = s[np.isfinite(s)]
                v = tb[:, :, list(d)]
                rows.append({"age_band": ab, "depth_band": db, "n_participants": len(tb),
                             "sd_median": np.median(s), "sd_q25": np.quantile(s, .25), "sd_q75": np.quantile(s, .75),
                             "t_mean": np.nanmean(v)})
    return pd.DataFrame(rows)


def young_loo_residuals(data):
    """LOO log-MD residuals of M01u at the fixed T-layer bandwidth (37 refits)."""
    y, x = data["young_y"], data["young_x"]
    weights = task4.kernel_weights(data["graph"], T_BANDWIDTH, data["nodes"])[:, data["nodes"]]
    res = np.full(y.shape, np.nan)
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        fit = task4.fit_profiles(y[keep], x[keep], "log", centered=True)
        model = task4.pool_with_weights(fit, weights, False, "none")
        loc, _, _ = task4.predict_depths(model, x[i:i + 1])
        res[i] = task4.transform_profiles(y[i:i + 1], "log")[0] - loc[0]
    full = task4.pool_with_weights(task4.fit_profiles(y, x, "log", centered=True), weights, False, "none")
    return res, full


def slopes(values, age, weights=None):
    """Per-position OLS slope of values (n, P) on age (per decade), NaN-aware.

    weights (B, n) bootstrap counts; returns (B, P) (or (P,) if weights is None).
    """
    a = age / 10
    m = np.isfinite(values)
    v = np.where(m, values, 0.)
    mf = m.astype(float)
    w = np.ones((1, len(a))) if weights is None else weights
    s0, sa, saa = w @ mf, w @ (mf * a[:, None]), w @ (mf * a[:, None] ** 2)
    sr, sar = w @ v, w @ (v * a[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        den = s0 * saa - sa ** 2
        out = np.where((s0 >= 5) & (den > 1e-12), (s0 * sar - sa * sr) / den, np.nan)
    return out[0] if weights is None else out


def band_mean(slope_mat):
    """(..., nodes*depths) -> dict band -> (...) nanmean over the band positions."""
    s = slope_mat.reshape(*slope_mat.shape[:-1], -1, base.N_DEPTHS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {b: np.nanmean(s[..., list(d)], axis=(-1, -2)) for b, d in DEPTH_BANDS.items()}


def boot_band_slopes(values, age, draws, seed, chunk=200):
    rng = np.random.default_rng(seed)
    n = len(age)
    out = {b: [] for b in DEPTH_BANDS}
    flat = values.reshape(n, -1)
    for start in range(0, draws, chunk):
        k = min(chunk, draws - start)
        idx = rng.integers(n, size=(k, n))
        w = np.zeros((k, n))
        np.add.at(w, (np.repeat(np.arange(k), n), idx.ravel()), 1)
        bm = band_mean(slopes(flat, age, w))
        for b in out:
            out[b].append(bm[b])
    return {b: np.concatenate(v) for b, v in out.items()}


def b3(data, young_age, older_rows, older_age, t_older, draws):
    res_young, full = young_loo_residuals(data)
    loc, _, _ = task4.predict_depths(full, data["x_t"][older_rows])
    res_older = task4.transform_profiles(data["y"][older_rows], "log") - loc
    groups = {"young_loo_logmd_residual": (res_young, young_age, SEED),
              "older_logmd_residual": (res_older, older_age, SEED + 1),
              "older_T": (t_older, older_age, SEED + 2)}
    point, boot = {}, {}
    for name, (v, a, seed) in groups.items():
        point[name] = band_mean(slopes(v.reshape(len(a), -1), a))
        boot[name] = boot_band_slopes(v, a, draws, seed)
    rows = []
    for b in DEPTH_BANDS:
        row = {"depth_band": b}
        for name in groups:
            s = boot[name][b]
            row.update({f"{name}_slope": point[name][b], f"{name}_ci_low": np.nanquantile(s, .025),
                        f"{name}_ci_high": np.nanquantile(s, .975)})
        ratio = boot["young_loo_logmd_residual"][b] / boot["older_logmd_residual"][b]
        row.update(ratio_young_over_older=point["young_loo_logmd_residual"][b] / point["older_logmd_residual"][b],
                   ratio_ci_low=np.nanquantile(ratio, .025), ratio_ci_high=np.nanquantile(ratio, .975))
        row["anchor_bias_flag"] = bool(row["ratio_young_over_older"] >= ANCHOR_RATIO)
        rows.append(row)
    return pd.DataFrame(rows), res_young


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    out = ROOT / ("v4_agebands_smoke" if smoke else "v4_agebands")
    out.mkdir(parents=True, exist_ok=True)
    pz = pd.read_csv(T6 / "z_layer/participants.csv", dtype={"subject_id": str})
    pt = pd.read_csv(T6 / "t_layer/participants.csv", dtype={"subject_id": str})
    if not pz.subject_id.equals(pt.subject_id):
        raise ValueError("Z and T participant orders differ")
    older = pz.z_scoring.eq("older_cn_oof").to_numpy()
    if older.sum() != 156 or not pt.diagnosis_at_scan[older].eq("Normal").all():
        raise ValueError("Expected 156 older CN with OOF Z")
    ages = pz.loc[older, "age_at_scan"].to_numpy(float)
    z = np.load(T6 / "z_layer/z_M01u.npy", mmap_mode="r")
    t = np.load(T6 / "t_layer/target_t_M01u.npy", mmap_mode="r")
    data = load(smoke)
    if smoke:
        nodes = data["nodes"]
        z, t = np.asarray(z)[:, nodes], np.asarray(t)[:, nodes]
    z_old, t_old = np.asarray(z)[older].astype(float), np.asarray(t)[older].astype(float)
    t1, t1s = b1(z_old, ages)
    t2 = b2(t_old, ages)
    young, *_ = warped_delta.inputs()
    young = young.set_index("subject_id").loc[data["young_ids"]]
    if not np.array_equal(data["targets"].subject_id.to_numpy(str), pz.subject_id.to_numpy(str)):
        raise ValueError("task6 loader order differs from the stored participants")
    t3, res_young = b3(data, young.actual_age.to_numpy(float), older, ages, t_old, 20 if smoke else DRAWS)
    t1.to_csv(out / "b1_z_calibration_by_ageband.csv", index=False)
    t1s.to_csv(out / "b1_z_mean_sd_by_ageband.csv", index=False)
    t2.to_csv(out / "b2_t_scale_by_ageband.csv", index=False)
    t3.to_csv(out / "b3_young_vs_older_age_slopes.csv", index=False)
    if not smoke:
        np.save(out / "young_loo_logmd_residuals_5mm.npy", res_young.astype(np.float32))
    for name, tab in (("B1", t1), ("B1 mean/SD", t1s), ("B2", t2), ("B3", t3)):
        print(name), print(tab.to_string())
    base.write_json(out / "run_metadata.json", {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "config_sha256": hashlib.sha256(json.dumps([AGE_BANDS, COVER, TAIL, ANCHOR_RATIO, SEED, DRAWS,
                                                    T_BANDWIDTH]).encode()).hexdigest(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode,
        "n_older_cn": int(older.sum()), "n_young": int(len(data["young_ids"])),
        "age_band_n": {k: int(sum(age_band(a) == k for a in ages)) for k in AGE_BANDS},
        "inputs": [str(T6 / "z_layer/z_M01u.npy"), str(T6 / "t_layer/target_t_M01u.npy")],
        "young_residuals": f"M01u LOO refits at fixed {T_BANDWIDTH} mm, log MD, no age term",
        "elapsed_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
