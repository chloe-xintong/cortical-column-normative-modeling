"""Registered A9 geometry/CSF quintiles, A8-bootstrap CIs, and spatial spins."""
import json
from pathlib import Path

import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
FS = Path("/home/apps/freesurfer/subjects/fsaverage/surf")
N_DRAWS = 2000
N_SPINS = 1000
SEED = 20261209


def corr(a, b):
    a = rankdata(a); b = rankdata(b)
    a -= a.mean(); b -= b.mean()
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


def demean(values, labels):
    out = values.astype(float).copy()
    for label in np.unique(labels):
        ok = labels == label
        out[ok] -= out[ok].mean(axis=0)
    return out


def spin_maps(coords, hemis, rng):
    rotation = Rotation.random(random_state=rng).as_matrix()
    mirror = np.diag([-1., 1., 1.])
    index = np.empty(len(hemis), int)
    for hemi, matrix in (("lh", rotation), ("rh", mirror @ rotation @ mirror)):
        ix = np.flatnonzero(hemis == hemi)
        tree = cKDTree(coords[ix])
        # Same rotation is applied to every predictor map in this iteration.
        index[ix] = ix[tree.query(coords[ix] @ matrix, k=1)[1]]
    assert np.array_equal(hemis[index], hemis)
    return index


def main():
    pos = pd.read_csv(ROOT.parents[1] / "figure6_modeling/outputs/task6/t_layer/positions.csv")
    meta = pos.loc[pos.depth_index.eq(0)].sort_values("node_position").reset_index(drop=True)
    assert len(meta) == 4687 and np.array_equal(meta.node_position, np.arange(4687))
    hemis = meta.hemisphere.to_numpy(str)
    vertex = meta.fsaverage_vertex_id.to_numpy(int)
    labels = (meta.hemisphere + "_" + meta.dk_label_name).to_numpy(str)
    assert len(np.unique(labels)) == 68
    coords = np.empty((4687, 3))
    predictors = {"csf_increase": pd.read_csv(ROOT / "a9_outer_csf_age_slope.csv")
                  .csf_age_slope_per_year.to_numpy(float)}
    for hemi in ("lh", "rh"):
        ix = np.flatnonzero(hemis == hemi)
        assert vertex[ix].min() >= 0 and vertex[ix].max() < 2562
        sphere, _ = fsio.read_geometry(str(FS / f"{hemi}.sphere"))
        coords[ix] = sphere[vertex[ix]]
        for name in ("sulc", "curv"):
            arr = fsio.read_morph_data(str(FS / f"{hemi}.{name}"))
            predictors.setdefault(name, np.full(4687, np.nan))[ix] = arr[vertex[ix]]
    coords /= np.linalg.norm(coords, axis=1)[:, None]
    assert all(np.isfinite(x).all() for x in predictors.values())
    point = pd.read_csv(ROOT / "a8_node_delta_point.csv")
    y = point[[f"PC{i}_delta_T_equivalent" for i in (1, 2, 3)]].to_numpy(float)
    assert y.shape == (4687, 3) and np.isfinite(y).all()
    draws = np.empty((N_DRAWS, 4687, 3), np.float32)
    for i in range(N_DRAWS):
        with np.load(ROOT / "a8_bootstrap" / f"draw_{i:04d}.npz") as z:
            draws[i] = z["delta_teq"]
    assert np.isfinite(draws).all()
    # A8 amendment 3 (A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md): poorly supported node cells are missing.
    from analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap import support_flags
    flags = support_flags()
    draws[flags] = np.nan
    # Fixed spatial bins, with node index as the tie breaker.
    quintile_rows = []
    correlation_rows = []
    rng = np.random.default_rng(SEED)
    spin_index = [spin_maps(coords, hemis, rng) for _ in range(N_SPINS)]
    effective = len({ix.tobytes() for ix in spin_index})
    assert effective >= N_SPINS
    for name, x in predictors.items():
        order = np.lexsort((np.arange(len(x)), x))
        bins = np.empty(len(x), int)
        for k, ix in enumerate(np.array_split(order, 5)):
            bins[ix] = k
        assert np.bincount(bins).max() - np.bincount(bins).min() <= 1
        for k in range(5):
            ok = bins == k
            sample = np.nanmean(draws[:, ok, :], axis=1)
            low, high = np.percentile(sample, [2.5, 97.5], axis=0)
            for pc in range(3):
                quintile_rows.append(dict(predictor=name, quintile=k+1, n_nodes=int(ok.sum()),
                                          pc=pc+1, delta_T_equivalent=y[ok, pc].mean(),
                                          ci95_low=low[pc], ci95_high=high[pc]))
        for residual in (False, True):
            xx = demean(x, labels) if residual else x
            yy = demean(y, labels) if residual else y
            # Region demeaning is repeated for each bootstrap outcome; the
            # predictor and its rotated versions use the same fixed labels.
            for pc in range(3):
                obs = corr(xx, yy[:, pc])
                boot = np.empty(N_DRAWS)
                for i in range(N_DRAWS):
                    f = np.isfinite(draws[i, :, pc])
                    if residual:
                        v = demean(draws[i, f, pc], labels[f]); xb = demean(x[f], labels[f])
                    else:
                        v = draws[i, f, pc]; xb = xx[f]
                    boot[i] = corr(xb, v)
                null = np.empty(N_SPINS)
                for i, ix in enumerate(spin_index):
                    spun = x[ix]
                    if residual:
                        spun = demean(spun, labels)
                    null[i] = corr(spun, yy[:, pc])
                correlation_rows.append(dict(predictor=name, pc=pc+1,
                                             dk_demeaned=residual, n_nodes=len(x), rho=obs,
                                             ci95_low=np.percentile(boot, 2.5),
                                             ci95_high=np.percentile(boot, 97.5),
                                             spin_p=(1+np.sum(np.abs(null)>=abs(obs)))/(N_SPINS+1),
                                             effective_rotations=effective))
        print("completed", name, flush=True)
    pd.DataFrame(quintile_rows).to_csv(ROOT / "a9_quintiles.csv", index=False)
    pd.DataFrame(correlation_rows).to_csv(ROOT / "a9_correlations.csv", index=False)
    key = pd.DataFrame(quintile_rows).query("predictor == 'csf_increase' and quintile == 1 and pc == 2").iloc[0]
    (ROOT / "a9_summary.json").write_text(json.dumps({
        "n_cn": 193, "n_nodes": 4687, "n_bootstrap": N_DRAWS,
        "spin_seed": SEED, "effective_rotations": effective,
        "pc2_lowest_csf_quintile_delta": float(key.delta_T_equivalent),
        "pc2_lowest_csf_quintile_ci95": [float(key.ci95_low), float(key.ci95_high)],
        "pc2_lowest_csf_ci_excludes_zero": bool(key.ci95_low > 0 or key.ci95_high < 0),
        "csf_support": "outer PVE sum within 0.95..1.05 at every depth; partial T1 extraction support excluded",
        "template": str(FS), "a8_repair_audit": "A8_REPAIR_AUDIT_2026-12-05.md",
    }, indent=2) + "\n")
    print("A9 complete", flush=True)


if __name__ == "__main__":
    main()
