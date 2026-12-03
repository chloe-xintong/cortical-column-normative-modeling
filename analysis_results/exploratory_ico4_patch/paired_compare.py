"""SS-E1 section 4: paired subject bootstrap of ico4 patch-mean vs SSU references (read-only).

Delta R2 = R2(pred) - R2(intercept baseline), R2 = 1 - mean subject loss / var(age), subject loss =
mean OOF squared error over 20 repeats; variance recomputed each draw. Difference = patch - reference.
One-sided p = P(diff <= 0); MDE = 2.49 x bootstrap SE. Descriptive, no Holm.
"""
import hashlib, json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "analysis_results/exploratory_ico4_patch"
SSU = REPO / "analysis_results/spatial_scale_unified"
REFS = ["ico4", "DK", "Schaefer400", "ico5", "fsaverage"]
SEED, DRAWS = 20261202, 10_000


def subject_losses(df):
    g = df.assign(l=(df.prediction - df.age) ** 2, b=(df.baseline_prediction - df.age) ** 2)
    return g.groupby("subject_id").agg(age=("age", "first"), l=("l", "mean"), b=("b", "mean"), n=("l", "size"))


def main():
    patch = pd.concat(pd.read_csv(f) for f in sorted((HERE / "models").glob("oof_repeat_*.csv")))
    ssu = pd.read_csv(SSU / "outputs/summary/all_oof_predictions.csv")
    ssu = ssu[ssu.md_transform.eq("log") & ssu.variant.eq("unified")]
    # same folds check
    key = ["subject_id", "repeat", "outer_fold"]
    rng = np.random.default_rng(SEED)
    ids = np.sort(patch.subject_id.unique())
    idx = rng.integers(len(ids), size=(DRAWS, len(ids)))
    rows, metrics = [], []
    for analysis in ("primary", "thickness_adjusted"):
        p_a, s_a = patch[patch.analysis.eq(analysis)], ssu[ssu.analysis.eq(analysis)]
        ref_folds = s_a[s_a.scale.eq("ico4")][key].sort_values(key).reset_index(drop=True)
        losses = {}
        for rep, g in p_a.groupby("representation"):
            f = g[key].sort_values(key).reset_index(drop=True)
            if not f.equals(ref_folds):
                raise ValueError(f"fold assignment differs for {rep}")
            losses[rep] = subject_losses(g).loc[ids]
        for sc in REFS:
            losses[sc] = subject_losses(s_a[s_a.scale.eq(sc)]).loc[ids]
        age = losses["ico4"].age.to_numpy()
        base = losses["ico4"].b.to_numpy()
        for name, L in losses.items():
            if not np.allclose(L.b.to_numpy(), base):
                raise ValueError(f"baseline differs for {name}")
        var_b = np.var(age[idx], axis=1)
        def dr2(L, i=None):
            l, b = (L.l.to_numpy(), base) if i is None else (L.l.to_numpy()[i], base[i])
            v = np.var(age) if i is None else var_b
            return (b.mean(-1) - l.mean(-1)) / v
        for name, L in losses.items():
            metrics.append({"analysis": analysis, "representation": name, "n": len(L),
                            "delta_r2": dr2(L),
                            "mse": L.l.mean()})
        for rep in ("patch_full", "patch_colmean", "patch_pca3"):
            for sc in REFS:
                d0 = (losses[sc].l.mean() - losses[rep].l.mean()) / np.var(age)
                db = (losses[sc].l.to_numpy()[idx].mean(1) - losses[rep].l.to_numpy()[idx].mean(1)) / var_b
                se = db.std(ddof=1)
                rows.append({"analysis": analysis, "patch": rep, "reference": sc,
                             "reference_kind": "point-sampled full profile" if sc.startswith(("ico", "fs")) else "parcel profile",
                             "delta_r2_difference": d0, "ci_low": np.quantile(db, .025), "ci_high": np.quantile(db, .975),
                             "p_one_sided": float(np.mean(db <= 0)), "boot_se": se, "mde": 2.49 * se,
                             "matched_representation": rep == "patch_full"})
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "paired_comparisons.csv", index=False)
    pd.DataFrame(metrics).to_csv(HERE / "metrics.csv", index=False)
    print(pd.DataFrame(metrics).round(4).to_string()); print(out.round(4).to_string())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    json.dump({"git_hash": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
               "source_sha256": sha(__file__), "ssu_config_sha256": sha(SSU / "config.json"),
               "ssu_oof_sha256": sha(SSU / "outputs/summary/all_oof_predictions.csv"),
               "seed": SEED, "draws": DRAWS, "n_subjects": len(ids),
               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
               "note": "SSU has no ico4 point-sampled colmean/PCA-3 OOF; only full-profile comparison is matched for item 1"},
              open(HERE / "run_metadata_paired.json", "w"), indent=1)


if __name__ == "__main__":
    main()
