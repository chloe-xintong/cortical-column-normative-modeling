"""A9 outer 0-35% CSF age-slope predictor on the frozen 193-CN/4687-node order."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import task6, v4z

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "analysis_results/csf_pve/outputs/depth_pve/primary_cn193"
ROSTER = ROOT / "analysis_results/csf_pve/primary_cn193_manifest.csv"
OUT = Path(__file__).resolve().parent


def main():
    c = v4z.cohort(False)
    roster = pd.read_csv(ROSTER)
    assert len(roster) == 193 and np.array_equal(roster.subject_id.to_numpy(), c["ids"])
    positions = pd.read_csv(ROOT / "analysis_results/figure6_modeling/outputs/task6/t_layer/positions.csv")
    nodes = positions.loc[positions.depth_index.eq(0)].sort_values("node_position")
    assert len(nodes) == 4687 and np.array_equal(nodes.node_position, np.arange(4687))
    values = np.full((193, 4687), np.nan, np.float32)
    for i, sid in enumerate(c["ids"]):
        for hemi in ("lh", "rh"):
            rows = nodes.hemisphere.eq(hemi).to_numpy()
            vertices = nodes.loc[rows, "fsaverage_vertex_id"].to_numpy(int)
            path = INPUT / sid / f"{sid}_{hemi}_pve_depth.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path) as z:
                assert np.array_equal(z["fsaverage_vertex_id"], np.arange(len(z["fsaverage_vertex_id"])))
                tissue = z["pve"][vertices, :8, :]
                geometry = z["valid_geometry"][vertices, :8]
            assert tissue.shape == (rows.sum(), 8, 3)
            tissue_sum = tissue.sum(axis=-1)
            complete = geometry.all(axis=1) & np.isfinite(tissue).all(axis=(1, 2))
            complete &= (np.abs(tissue_sum - 1) < .05).all(axis=1)
            # Partial T1 support is missing; structural zeros are not tissue.
            values[i, rows] = np.where(complete, tissue[:, :, 0].mean(axis=1), np.nan)
        if (i+1) % 25 == 0:
            print("sampled", i+1, "/193", flush=True)
    assert values.shape == (193, 4687)
    n = np.isfinite(values).sum(axis=0)
    slope = np.full(4687, np.nan)
    age = c["age"].astype(float)
    for j in range(4687):
        ok = np.isfinite(values[:, j])
        if ok.sum() < 3:
            continue
        x = age[ok] - age[ok].mean()
        slope[j] = np.dot(x, values[ok, j] - values[ok, j].mean()) / np.dot(x, x)
    assert np.isfinite(slope).sum() > 4000
    np.save(OUT / "a9_outer_csf_by_subject.npy", values)
    pd.DataFrame({"node_position": np.arange(4687), "csf_age_slope_per_year": slope,
                  "n_subjects": n}).to_csv(OUT / "a9_outer_csf_age_slope.csv", index=False)
    (OUT / "a9_csf_predictor_metadata.json").write_text(json.dumps({
        "cohort_n": 193, "n_young": 37, "n_older": 156,
        "depth_indices": list(range(8)), "depth_fraction": "0 to 0.35 inclusive",
        "partial_T1_support": "excluded when any outer depth has PVE sum outside 0.95..1.05",
        "n_nodes_with_slope": int(np.isfinite(slope).sum()),
        "source": "primary_cn193 PVE depth profiles, A8 node order",
    }, indent=2) + "\n")
    print("A9 CSF slope", np.isfinite(slope).sum(), "nodes", flush=True)


if __name__ == "__main__":
    main()
