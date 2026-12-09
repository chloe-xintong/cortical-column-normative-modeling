"""R9 depth contrast (outer 20-35% minus inner 65-80%) and 0.25 mm boundary shift.

Amendment R9-A1 (2026-12-02) replaces the 0.25 mm boundary shift of R9 1.4:
the "shifted" condition uses fixed-fraction bands from the stored samples
(outer 25-40% = indices 5-8, inner 60-75% = 12-15); no length check, no node
dropped (4,517-node mask). shift_profiles() is kept for the superseded route.

Stages
  --stage mask     R9 Step 1: node mask (thickness gap in the frozen 186 cohort,
                   length check L >= 1.0 mm in every participant), bilateral DK
                   region list (>= 5 nodes), participant list. No outcome is read.
  --stage compute  C and R under both boundary conditions, Models A/B (OLS, HC3),
                   participant bootstrap, diagnostics (R9 1.7) and the whole-cortex
                   sensitivity analyses (R9 1.8).

Depth convention: index k = 0..20 at fraction f = k/20, 0 = pial, 1 = white.
Shifted fraction f' = delta + f (1 - 2 delta), delta = 0.25 / L (per participant
and node). MD is reported in 1e-3 mm^2/s.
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

from analysis_results.figure6_new import run_young_reference as base, warped_delta

ROOT = base.REPO / "analysis_results/figure6_modeling/outputs"
COLUMNS = Path("/mnt/newStor/paros/paros_WORK/xintong/results/fsaverage_result/columns")
FROZEN = base.FIGURE6_ROOT / "frozen_cohort_manifest.csv"
OUTER, INNER = (4, 5, 6, 7), (13, 14, 15, 16)
OUTER_SHIFT, INNER_SHIFT = (5, 6, 7, 8), (12, 13, 14, 15)      # R9-A1
STATUS = "R9-A1 (fixed-fraction band shift)"
SHIFT_MM, MIN_LENGTH_MM, MIN_REGION_NODES = 0.25, 1.0, 5
EXCLUDED_LABELS = {"unknown", "medialwall", "corpuscallosum", ""}
SEED, DRAWS = 1969, 10_000
UNIT = 1e3                                   # mm^2/s -> 1e-3 mm^2/s
FITS = [(m, b) for b in ("original", "shifted") for m in ("A", "B")]


# ---------------------------------------------------------------- inputs
def participants():
    young, targets, *_ = warped_delta.inputs()
    older = targets[targets.diagnosis_at_scan.eq("Normal") & targets.matrix_source.eq("figure5_6")]
    frame = pd.concat([
        young[["subject_id", "actual_age", "SUBJECT_SEX", "matrix_row_index"]]
        .rename(columns={"actual_age": "age"}).assign(group="young_cn"),
        older[["subject_id", "actual_age", "SUBJECT_SEX", "matrix_row_index"]]
        .rename(columns={"actual_age": "age"}).assign(group="older_cn"),
    ], ignore_index=True)
    frame["matrix_row_index"] = frame.matrix_row_index.astype(int)
    return frame


def node_metadata():
    return pd.read_csv(base.FIGURE6_ROOT / "ico4_node_metadata.csv").sort_values("node_index").reset_index(drop=True)


def read_columns(subject, nodes, keys=("column_length", "cortical_thickness", "template_label_name"), profiles=False):
    out = {k: [] for k in keys}
    if profiles:
        out["profiles"] = []
    for hemi in ("lh", "rh"):
        sel = nodes.hemisphere.eq(hemi).to_numpy()
        vid = nodes.loc[sel, "fsaverage_vertex_id"].to_numpy(int)
        with np.load(COLUMNS / subject / "profiles" / f"{subject}_{hemi}_md_profiles.npz") as z:
            if not np.array_equal(z["fsaverage_vertex_id"], np.arange(len(z["fsaverage_vertex_id"]))):
                raise ValueError(f"{subject} {hemi}: unexpected vertex order")
            if not np.allclose(z["depth_fractions"], np.linspace(0, 1, 21)):
                raise ValueError("depth fractions")
            for k in keys:
                out[k].append(z[k][vid])
            if profiles:
                prof = z["profiles"][vid].astype(float)
                valid = (z["column_valid"] & z["in_analysis_mask"])[vid]
                prof[~valid] = np.nan
                out["profiles"].append(prof)
    return {k: np.concatenate(v) for k, v in out.items()}


def thickness_gap_nodes():
    """Nodes without complete thickness in the frozen 186 cohort (expected 170)."""
    manifest = pd.read_csv(FROZEN, dtype={"subject_id": str})
    ids = manifest.loc[manifest.included.astype(bool), "subject_id"]
    order = pd.read_csv(base.FEATURE_ROOT / "subject_order.csv", dtype={"subject_id": str})
    rows = order.reset_index().set_index("subject_id").loc[ids, "index"].to_numpy(int)
    thick = np.load(base.FIGURE6_ROOT / "inputs/X_ico4_local_freesurfer_thickness.npy", mmap_mode="r")
    return len(ids), ~np.isfinite(np.asarray(thick)[rows]).all(axis=0)


# ---------------------------------------------------------------- stage: mask
def stage_mask(out, smoke):
    people = participants()
    nodes = node_metadata()
    if smoke:
        people = people.iloc[[0, 1, 2, 40, 41]]
    n186, gap = thickness_gap_nodes()
    lengths, labels = [], None
    for s in people.subject_id:
        c = read_columns(s, nodes, keys=("column_length", "template_label_name"))
        lengths.append(c["column_length"])
        if labels is None:
            labels = c["template_label_name"].astype(str)
        elif not np.array_equal(labels, c["template_label_name"].astype(str)):
            raise ValueError(f"{s}: template labels differ")
    lengths = np.asarray(lengths, float)
    short = (lengths < MIN_LENGTH_MM).any(axis=0)          # NaN lengths are not "short"
    excluded_label = np.isin(labels, list(EXCLUDED_LABELS))
    base_mask = ~gap & ~excluded_label
    mask = base_mask                                    # R9-A1: length check reported only
    table = nodes[["node_index", "hemisphere", "ico_node_id", "fsaverage_vertex_id"]].assign(
        template_label_name=labels, thickness_gap_186=gap, excluded_label=excluded_label,
        min_length_mm=np.nanmin(lengths, axis=0), length_fail=short, in_mask=mask)
    regions = (table[table.in_mask].groupby("template_label_name").size().rename("n_nodes").reset_index())
    all_regions = sorted(set(labels) - EXCLUDED_LABELS)
    regions = pd.DataFrame({"template_label_name": all_regions}).merge(regions, how="left").fillna({"n_nodes": 0})
    regions["n_nodes"] = regions.n_nodes.astype(int)
    regions["analysed"] = regions.n_nodes >= MIN_REGION_NODES
    table.to_csv(out / "node_mask.csv", index=False)
    regions.to_csv(out / "region_list.csv", index=False)
    people.to_csv(out / "participants.csv", index=False)
    cohort = pd.DataFrame([
        ("participants (young CN 28-49 + older CN 50-78)", len(people)),
        ("young CN", int(people.group.eq("young_cn").sum())),
        ("older CN", int(people.group.eq("older_cn").sum())),
        ("ico4 nodes", len(nodes)),
        (f"thickness gap in frozen cohort (n = {n186})", int(gap.sum())),
        ("unknown / medial wall label (after thickness gap)", int((excluded_label & ~gap).sum())),
        ("length check L < 1.0 mm (reported only, R9-A1: not dropped)", int((short & base_mask).sum())),
        ("nodes in mask", int(mask.sum())),
        ("DK bilateral regions", len(regions)),
        ("regions analysed (>= 5 nodes)", int(regions.analysed.sum())),
    ], columns=["item", "value"])
    cohort.to_csv(out / "cohort_mask_table.csv", index=False)
    return cohort, {"n186": n186}


# ---------------------------------------------------------------- shift
def shift_profiles(profiles, length, delta_mm=SHIFT_MM):
    """Linear interpolation of 21-sample profiles at f' = d + f (1 - 2 d), d = delta_mm / length.

    profiles (..., 21), length (...). With delta_mm = 0 the stored profiles are returned.
    """
    f = np.linspace(0, 1, 21)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(length > 0, delta_mm / length, np.nan)[..., None]
    pos = (d + f * (1 - 2 * d)) * 20
    lo = np.clip(np.floor(np.nan_to_num(pos)).astype(int), 0, 19)
    w = pos - lo
    a = np.take_along_axis(profiles, lo, axis=-1)
    b = np.take_along_axis(profiles, lo + 1, axis=-1)
    out = a + w * (b - a)
    out = np.where(w == 0, a, out)                      # exact at sample points (NaN-safe neighbour)
    out[~np.isfinite(pos)] = np.nan
    return out


def contrast(profiles, outer_idx=OUTER, inner_idx=INNER):
    """Node-level outer, inner, ribbon means (..., nodes)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        outer = profiles[..., list(outer_idx)].mean(-1)
        inner = profiles[..., list(inner_idx)].mean(-1)
        ribbon = profiles.mean(-1)
    return outer, inner, ribbon


# ---------------------------------------------------------------- models
def design(frame, model, extra=()):
    cols = {"intercept": np.ones(len(frame)), "age_decade": frame.age_decade - frame.age_decade.mean(),
            "female": (frame.sex == 2).astype(float), "thickness": frame.thickness - frame.thickness.mean()}
    for e in extra:
        cols[e] = frame[e].to_numpy()
    if model == "B":
        cols["R"] = frame.R - frame.R.mean()
    return pd.DataFrame(cols)


def ols_hc3(y, x):
    import statsmodels.api as sm
    fit = sm.OLS(np.asarray(y, float), x).fit(cov_type="HC3")
    ci = fit.conf_int().loc["age_decade"]
    infl = fit.get_influence().cooks_distance[0]
    return fit, {"beta": fit.params["age_decade"], "se": fit.bse["age_decade"], "ci_low": ci[0],
                 "ci_high": ci[1], "p": fit.pvalues["age_decade"], "n": int(fit.nobs)}, infl


def beta_age(y, x):
    return np.linalg.lstsq(x, y, rcond=None)[0][1]


def frames(people, values, log=False):
    """Per boundary condition: participant frame with C, R (log versions if log)."""
    out = {}
    for b in ("original", "shifted"):
        o, i, r = values[b]
        f = people.copy()
        if log:
            f["C"], f["R"] = np.log(o) - np.log(i), np.log(r)
        else:
            f["C"], f["R"] = (o - i) * UNIT, r * UNIT
        out[b] = f
    return out


def fit_all(fr, extra=(), quadratic=False):
    rows, fits = [], {}
    for model, b in FITS:
        f = fr[b]
        if quadratic:
            a = f.age_decade - f.age_decade.mean()
            f = f.assign(age2=a ** 2)
        x = design(f, model, ("age2",) if quadratic else extra)
        fit, r, cook = ols_hc3(f.C, x)
        fits[(model, b)] = (fit, x, cook)
        rows.append({"model": model, "boundary": b, **r})
    return pd.DataFrame(rows), fits


def bootstrap(fr, draws, seed, quadratic=False):
    rng = np.random.default_rng(seed)
    n = len(fr["original"])
    mats = {}
    for model, b in FITS:
        f = fr[b]
        if quadratic:
            a = f.age_decade - f.age_decade.mean()
            f = f.assign(age2=a ** 2)
        mats[(model, b)] = (design(f, model, ("age2",) if quadratic else ()).to_numpy(), f.C.to_numpy())
    res = np.full((draws, 4), np.nan)
    for d in range(draws):
        idx = rng.integers(n, size=n)
        for j, key in enumerate(FITS):
            x, y = mats[key]
            res[d, j] = beta_age(y[idx], x[idx])     # centring only moves the intercept
    return pd.DataFrame(res, columns=[f"{m}_{b}" for m, b in FITS])


def comparisons(point, boot):
    p = {f"{r.model}_{r.boundary}": r.beta for r in point.itertuples()}
    rows = []
    for name, a, b in (("beta_A - beta_B (original)", "A_original", "B_original"),
                       ("beta_A - beta_B (shifted)", "A_shifted", "B_shifted"),
                       ("delta_beta A (shifted - original)", "A_shifted", "A_original"),
                       ("delta_beta B (shifted - original)", "B_shifted", "B_original")):
        est, s = p[a] - p[b], boot[a] - boot[b]
        row = {"comparison": name, "estimate": est, "ci_low": s.quantile(.025), "ci_high": s.quantile(.975),
               "bootstrap_se": s.std(ddof=1)}
        if name.startswith("delta"):
            pct = 100 * s / boot[b]
            row.update(pct_change=100 * est / p[b], pct_ci_low=pct.quantile(.025), pct_ci_high=pct.quantile(.975))
        rows.append(row)
    return pd.DataFrame(rows)


def diagnostics(fr, fits):
    rows = []
    for b in ("original", "shifted"):
        f = fr[b]
        xb = design(f, "B")
        others = xb.drop(columns="R")
        resid = f.R - others @ np.linalg.lstsq(others, f.R, rcond=None)[0]
        vif = 1 / (resid.var() / f.R.var()) if f.R.var() > 0 else np.nan
        rows.append({"boundary": b, "corr_C_R": np.corrcoef(f.C, f.R)[0, 1], "vif_R_model_B": vif,
                     "corr_age_R": np.corrcoef(f.age, f.R)[0, 1]})
    return pd.DataFrame(rows)


def cook_refits(fr, fits):
    rows = []
    for (model, b), (fit, x, cook) in fits.items():
        n = len(cook)
        drop = cook > 4 / n
        _, r, _ = ols_hc3(fr[b].C[~drop], design(fr[b][~drop], model))
        rows.append({"model": model, "boundary": b, "n_cook_gt_4_over_n": int(drop.sum()),
                     "dropped_ids": ";".join(fr[b].subject_id[drop]), **{f"refit_{k}": v for k, v in r.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- stage: compute
def load_values(people, mask, nodes, smoke):
    sel = nodes[mask]
    n = len(people)
    prof = np.full((n, len(sel), 21), np.nan)
    length = np.full((n, len(sel)), np.nan)
    thick = np.full((n, len(sel)), np.nan)
    for i, s in enumerate(people.subject_id):
        c = read_columns(s, sel, keys=("column_length", "cortical_thickness"), profiles=True)
        prof[i], length[i], thick[i] = c["profiles"], c["column_length"], c["cortical_thickness"]
    prof[~(np.isfinite(prof) & (prof > 0)).all(-1)] = np.nan
    return prof, length, thick


def check_against_matrix(people, prof, nodes, mask):
    """Stored profiles must equal the Figure 5/6 ico4 matrix used by M01u."""
    md = np.load(base.FEATURE_ROOT / "matrices/X_ico4_md.npy", mmap_mode="r")
    idx = np.flatnonzero(mask)
    cols = (idx[:, None] * 21 + np.arange(21)).ravel()
    ref = np.asarray(md[people.matrix_row_index.to_numpy(int)][:, cols], float).reshape(len(people), len(idx), 21)
    ref[~(np.isfinite(ref) & (ref > 0)).all(-1)] = np.nan
    same_nan = np.array_equal(np.isnan(ref), np.isnan(prof))
    ok = np.isfinite(ref) & np.isfinite(prof)
    return {"same_missing_pattern": bool(same_nan), "max_abs_diff": float(np.abs(ref[ok] - prof[ok]).max())}


def whole_cortex(prof, length, thick):
    """R9-A1: both conditions from the stored samples; shifted = bands 5-8 / 12-15."""
    vals = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        valid = np.isfinite(prof).all(-1)
        p = np.where(valid[..., None], prof, np.nan)
        for b, (oi, ii) in (("original", (OUTER, INNER)), ("shifted", (OUTER_SHIFT, INNER_SHIFT))):
            o, i, r = contrast(p, oi, ii)
            vals[b] = (np.nanmean(o, 1), np.nanmean(i, 1), np.nanmean(r, 1))
        th = np.nanmean(np.where(np.isfinite(thick), thick, np.nan), 1)
    return vals, th, valid


def stage_compute(out, smoke, draws):
    people = pd.read_csv(out / "participants.csv", dtype={"subject_id": str})
    mask_table = pd.read_csv(out / "node_mask.csv")
    nodes = node_metadata()
    mask = mask_table.in_mask.to_numpy(bool)
    if smoke:
        mask = mask & np.isin(mask_table.template_label_name, mask_table.template_label_name[mask].unique()[:2])
    prof, length, thick = load_values(people, mask, nodes, smoke)
    check = check_against_matrix(people, prof, nodes, mask)
    zero = shift_profiles(prof, length, 0.0)
    ok = np.isfinite(prof)
    rel = np.abs(zero[ok] - prof[ok]) / np.abs(prof[ok])
    check["delta0_max_rel_diff"] = float(rel.max())
    check["delta0_missing_same"] = bool(np.array_equal(np.isfinite(zero), ok))
    if check["delta0_max_rel_diff"] >= 1e-6:
        raise ValueError(f"delta = 0 does not reproduce stored profiles: {check}")
    vals, th, valid = whole_cortex(prof, length, thick)
    people = people.assign(age_decade=people.age / 10, sex=people.SUBJECT_SEX, thickness=th,
                           n_valid_nodes=valid.sum(1), n_mask_nodes=int(mask.sum()))
    need = np.isfinite(th) & people.sex.isin([1, 2]).to_numpy() & np.isfinite(people.age).to_numpy()
    for b in vals:
        need &= np.all([np.isfinite(v) & (v > 0) for v in vals[b]], axis=0)
    excluded = people.loc[~need, "subject_id"].tolist()
    people, vals = people[need].reset_index(drop=True), {b: tuple(v[need] for v in t) for b, t in vals.items()}
    tables = {}
    fr = frames(people, vals)
    point, fits = fit_all(fr)
    boot = bootstrap(fr, draws, SEED)
    tables["whole_cortex_fits"] = point
    tables["whole_cortex_comparisons"] = comparisons(point, boot)
    tables["diagnostics"] = diagnostics(fr, fits)
    tables["cook_sensitivity"] = cook_refits(fr, fits)
    sens = []
    older = people.group.eq("older_cn").to_numpy()
    for label, f2, quad in (
        ("older CN only", {b: f[older].reset_index(drop=True) for b, f in fr.items()}, False),
        ("log-ratio contrast (log R in model B)", frames(people, vals, log=True), False),
        ("age + age^2 (linear term at mean age)", fr, True),
    ):
        p2, _ = fit_all(f2, quadratic=quad)
        b2 = bootstrap(f2, draws, SEED + 1, quadratic=quad)
        c2 = comparisons(p2, b2)
        sens.append(p2.assign(analysis=label))
        sens.append(c2.assign(analysis=label))
    tables["sensitivity"] = pd.concat(sens, ignore_index=True)
    people.assign(**{f"{k}_{b}": v for b, t in vals.items() for k, v in zip(("outer", "inner", "ribbon"), t)}
                  ).to_csv(out / "participant_values.csv", index=False)
    boot.to_csv(out / "bootstrap_betas.csv.gz", index=False)
    for name, t in tables.items():
        t.insert(0, "status", STATUS)
        t.to_csv(out / f"{name}.csv", index=False)
    return tables, {"checks": check, "excluded_participants": excluded, "n": int(len(people)),
                    "n_young": int((~older).sum()), "n_older": int(older.sum()), "n_nodes": int(mask.sum()),
                    "node_values_missing_fraction": float(1 - valid[need].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--stage", choices=("mask", "compute"), required=True)
    args = parser.parse_args()
    started = time.time()
    smoke = args.mode == "smoke"
    out = ROOT / ("depth_contrast_r9_smoke" if smoke else "depth_contrast_r9")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "mask":
        table, extra = stage_mask(out, smoke)
        print(table.to_string())
    else:
        tables, extra = stage_compute(out, smoke, 20 if smoke else DRAWS)
        for k, t in tables.items():
            print(k), print(t.to_string())
    meta_path = out / "run_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[args.stage] = {
        "git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True).strip(),
        "source_sha256": base.sha256(Path(__file__)),
        "config_sha256": hashlib.sha256(json.dumps(
            [OUTER, INNER, OUTER_SHIFT, INNER_SHIFT, MIN_REGION_NODES, SEED, DRAWS]).encode()).hexdigest(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode,
        "shift": "R9-A1: stored samples, shifted bands outer 5-8 / inner 12-15; no length check",
        "elapsed_seconds": time.time() - started, **extra,
    }
    base.write_json(meta_path, meta)


if __name__ == "__main__":
    main()
