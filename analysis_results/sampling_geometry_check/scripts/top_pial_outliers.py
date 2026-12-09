"""Top-20 O2-FS pial-endpoint errors: location, curvature, and which sulcal bank the closest pial point is on."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel.freesurfer.io as fs
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
sys.path.insert(0, str(Path(__file__).parent))
from geometry_metrics import M, OUT, cortex_mask, BIN_NAMES, bin_thresholds, assign_bins
from exact_pial_distance import brute

rows = []
for sid in pd.read_csv(OUT / 'subjects_20.csv').subject_id:
    ex = np.load(OUT / 'geometry_points' / f'{sid}_pial_exact.npz')
    for h in ('lh', 'rh'):
        idx = ex[f'O2-FS__{h}__recomputed_index']; d = ex[f'O2-FS__{h}__pial_distance_exact_mm'][idx]
        for j in np.argsort(-d)[:20]:
            rows.append(dict(subject_id=sid, hemisphere=h, local=int(j), distance_mm=float(d[j])))
top = pd.DataFrame(rows).sort_values('distance_mm', ascending=False).head(20).reset_index(drop=True)
out = []
for r in top.itertuples():
    m = M.loc[r.subject_id]; fsdir = Path(m.freesurfer_subject_dir)
    ex = np.load(OUT / 'geometry_points' / f'{r.subject_id}_pial_exact.npz')
    h = r.hemisphere
    pial, pf = fs.read_geometry(str(fsdir / 'surf' / f'{h}.pial'))
    white, _ = fs.read_geometry(str(fsdir / 'surf' / f'{h}.white'))
    curv = fs.read_morph_data(str(fsdir / 'surf' / f'{h}.curv'))
    thick = fs.read_morph_data(str(fsdir / 'surf' / f'{h}.thickness'))
    cortex = cortex_mask(fsdir, h)
    idx = ex[f'O2-FS__{h}__recomputed_index']
    vertex = int(np.flatnonzero(cortex)[idx[r.local]])
    p = ex[f'O2-FS__{h}__point'][r.local]
    bd, bface, bq = brute(p, pial, pf)  # literal all-triangle brute force
    assert abs(bd - r.distance_mm) < 1e-9
    e = np.concatenate([pf[:, [0, 1]], pf[:, [1, 2]], pf[:, [2, 0]]])
    w = np.linalg.norm(pial[e[:, 0]] - pial[e[:, 1]], axis=1)
    g = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(pial),) * 2).tocsr()
    geo = dijkstra(g, indices=vertex, limit=60.0)
    geod = float(np.min(geo[pf[bface]]))
    # same bank: closest pial point reached along the pial surface within 3x the straight-line distance + 5 mm
    eu = float(np.linalg.norm(bq - pial[vertex]))
    a, b, c = pial[pf[bface]]
    n = np.cross(b - a, c - a); n /= np.linalg.norm(n)
    thr = bin_thresholds(curv[cortex])
    out.append(dict(subject_id=r.subject_id, hemisphere=h, native_vertex=vertex, distance_mm=round(r.distance_mm, 4),
                    curvature=float(curv[vertex]), curvature_bin=BIN_NAMES[assign_bins(np.array([curv[vertex]]), thr)[0]],
                    thickness_mm=float(thick[vertex]), own_pial_vertex_to_projected_mm=float(np.linalg.norm(p - pial[vertex])),
                    closest_point_to_own_pial_vertex_euclid_mm=eu, closest_point_geodesic_along_pial_mm=geod,
                    closest_bank='opposite' if (not np.isfinite(geod) or geod > 3 * eu + 5) else 'same',
                    side_of_closest_pial_face='outside_pial' if np.dot(p - bq, n) > 0 else 'inside_pial',
                    point_x=p[0], point_y=p[1], point_z=p[2], closest_x=bq[0], closest_y=bq[1], closest_z=bq[2]))
pd.DataFrame(out).to_csv(OUT / 'pial_endpoint_top20_o2fs.csv', index=False)
print(pd.DataFrame(out).iloc[:, :12].round(3).to_string())
