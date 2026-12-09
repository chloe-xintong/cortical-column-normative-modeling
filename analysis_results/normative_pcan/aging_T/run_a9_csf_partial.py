"""A9 CSF quintile and bootstrap associations; spin p requires separate run."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
N = 4687


def spearman(x, y):
    a, b = rankdata(x), rankdata(y)
    a -= a.mean(); b -= b.mean()
    return np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b))


def main():
    pred = pd.read_csv(ROOT / "a9_outer_csf_age_slope.csv")
    point = pd.read_csv(ROOT / "a8_node_delta_point.csv")
    assert len(pred) == len(point) == N
    x = pred.csf_age_slope_per_year.to_numpy(float)
    y = point[[f"PC{i}_delta_T_equivalent" for i in (1,2,3)]].to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    order = np.lexsort((np.arange(N), x))
    bins = np.empty(N, int)
    for b, ix in enumerate(np.array_split(order, 5)):
        bins[ix] = b
    assert np.bincount(bins).max() - np.bincount(bins).min() <= 1
    # A8 amendment 3 (A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md): poorly supported node cells are missing.
    from analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap import support_flags
    flags = support_flags()
    curves = np.empty((2000, 5, 3), np.float32)
    rho = np.empty((2000, 3), np.float32)
    for i in range(2000):
        with np.load(ROOT / "a8_bootstrap" / f"draw_{i:04d}.npz") as d:
            draw = d["delta_teq"].astype(float)
        draw[flags[i]] = np.nan
        for b in range(5):
            curves[i, b] = np.nanmean(draw[bins == b], axis=0)
        for pc in range(3):
            f = np.isfinite(draw[:, pc])
            rho[i, pc] = spearman(x[f], draw[f, pc])
    rows = []
    for b in range(5):
        mask = bins == b
        for pc in range(3):
            lo, hi = np.percentile(curves[:, b, pc], [2.5, 97.5])
            rows.append(dict(predictor="outer_CSF_age_slope", quintile=b+1,
                             n_nodes=int(mask.sum()), pc=pc+1,
                             delta_T_equivalent=float(y[mask, pc].mean()),
                             ci95_low=lo, ci95_high=hi))
    pd.DataFrame(rows).to_csv(ROOT / "a9_csf_quintile_partial.csv", index=False)
    pd.DataFrame([dict(pc=pc+1, rho=spearman(x, y[:, pc]),
                       ci95_low=np.percentile(rho[:, pc], 2.5),
                       ci95_high=np.percentile(rho[:, pc], 97.5),
                       spin_p=np.nan) for pc in range(3)]).to_csv(
                           ROOT / "a9_csf_correlations_partial.csv", index=False)
    print("A9 CSF partial complete; spin test and DK-demeaned version pending")


if __name__ == "__main__":
    main()
