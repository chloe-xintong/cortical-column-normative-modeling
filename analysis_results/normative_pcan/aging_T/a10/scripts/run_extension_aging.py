"""A10 extension, aging correspondence (exploratory, added 2026-12-08 after EXTENSION_PLAN.md; no correction).
Step 3 aging outcome maps vs T1w/T2w; Spearman rho + two-sided spin p (10,000 spins, seeds 20261209 + i);
thickness-controlled = residual-rank partial on young-CN mean local thickness (same as run_extension.py)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'scripts'))
from run_baseline import residual_rank, sphere_coords, spins  # noqa: E402

OUT = {'pc1_delta': 'PC1 Δ', 'pc2_delta': 'PC2 Δ', 'pc3_delta': 'PC3 Δ',
       'r9_a_slope': 'Depth contrast age slope, model A', 'r9_b_slope': 'Depth contrast age slope, model B'}
atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
regions = atlas.region.to_numpy(str)
xyz, cen = sphere_coords(atlas, regions)
rot = [Rotation.random(random_state=np.random.default_rng(20261209 + i)).as_matrix() for i in range(10_000)]
rows = []
for level, mapf, outf, coords, hemis in (
        ('node', 'extension_maps_nodes.csv', 'aging_node_maps.csv', xyz, atlas.hemisphere.to_numpy(str)),
        ('dk', 'extension_maps_dk.csv', 'aging_dk_maps.csv', cen, dk_atlas.hemisphere.to_numpy(str))):
    R, O = pd.read_csv(HERE / mapf), pd.read_csv(HERE / outf)
    if level == 'dk':
        R, O = R.sort_values('region').reset_index(drop=True), O.sort_values('region').reset_index(drop=True)
        assert np.array_equal(R.region, dk_atlas.region) and np.array_equal(O.region, dk_atlas.region)
    else:
        assert np.array_equal(R.node_position, atlas.node_position) and np.array_equal(O.node_position, atlas.node_position)
    x, th = R.t1w_t2w.to_numpy(float), R.young_thickness_mm.to_numpy(float)
    cache = {}
    for ok in OUT:
        y = O[ok].to_numpy(float)
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(th)
        k = valid.tobytes()
        if k not in cache:
            cache[k] = spins(coords, hemis, valid, rot)
        spun, xx, yy, tt = cache[k], x[valid], y[valid], th[valid]
        for version in ('raw', 'thickness_controlled'):
            if version == 'raw':
                obs = spearmanr(xx, yy).statistic
                null = np.array([spearmanr(xx[ix], yy).statistic for ix in spun])
            else:
                xr, yr = residual_rank(xx, tt[:, None]), residual_rank(yy, tt[:, None])
                obs = np.corrcoef(xr, yr)[0, 1]
                null = np.array([np.corrcoef(xr[ix], yr)[0, 1] for ix in spun])
            rows.append(dict(level=level, reference_map='t1w_t2w', outcome=ok, version=version, rho=float(obs),
                             spin_p=(1 + np.sum(np.abs(null) >= abs(obs))) / (len(null) + 1),
                             n_spatial_units=int(valid.sum()), status='exploratory, uncorrected'))
        print(level, ok, flush=True)
df = pd.DataFrame(rows)
df.to_csv(HERE / 'extension_aging_t1wt2w.csv', index=False)
w = df.pivot_table(index=['level', 'outcome'], columns='version', values=['rho', 'spin_p'], sort=False)
lines = ['', '## Addendum (2026-12-08): aging correspondence with T1w/T2w — exploratory, uncorrected', '',
         'Added after the plan, without a prior record. Outcomes: the Step 3 aging maps (`aging_node_maps.csv`, `aging_dk_maps.csv`): '
         'PC1–3 Δ and node age slopes of the depth contrast (models A and B). Reference: T1w/T2w (same sampling as above). '
         'Spearman ρ, two-sided spin p (10,000 rotations, seeds 20261209 + i); thickness-controlled = residual-rank partial on '
         'young-CN mean local thickness, as above. Not part of the 60-test BH family; no correction. '
         'Script `scripts/run_extension_aging.py`; table `extension_aging_t1wt2w.csv`.', '',
         '| Level | Outcome | ρ | spin p | ρ (thickness-controlled) | spin p |', '|---|---|---|---|---|---|']
for (lv, ok), r in w.iterrows():
    lines.append(f"| {lv} | {OUT[ok]} | {r[('rho','raw')]:.3f} | {r[('spin_p','raw')]:.4f} | "
                 f"{r[('rho','thickness_controlled')]:.3f} | {r[('spin_p','thickness_controlled')]:.4f} |")
with open(HERE / 'EXTENSION_RESULTS.md', 'a') as f:
    f.write('\n'.join(lines) + '\n')
