"""Distances and support diagnostics for A8 negative PC2 nodes."""
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel.freesurfer.io as fs
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from analysis_results.figure6_modeling import v4z

OUT=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[3]/'figure6_modeling'
flags=pd.read_csv(OUT/'node_flags.csv')
excluded=pd.read_csv(ROOT/'outputs/v2_simulation/excluded_170_nodes.csv')
assert len(excluded)==170
c=v4z.cohort(False)
thick=np.nanmedian(c['thick'],axis=0)
valid=np.isfinite(c['y']).all(axis=2)&(c['y']>0).all(axis=2)
coverage=valid.mean(axis=0)
assert len(thick)==len(coverage)==len(flags)==4687
flags['median_thickness_mm']=thick
flags['profile_coverage_fraction']=coverage
flags['distance_to_medial_wall_mm']=np.nan
flags['distance_to_excluded170_mm']=np.nan
for hemi in ('lh','rh'):
    surf=Path('/home/apps/freesurfer/subjects/fsaverage4')
    vertices,faces=fs.read_geometry(str(surf/'surf'/f'{hemi}.white'))
    n=len(vertices)
    cortex=fs.read_label(str(surf/'label'/f'{hemi}.cortex.label')).astype(int)
    medial=np.setdiff1d(np.arange(n),cortex)
    edges=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    lengths=np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
    graph=csr_matrix((np.r_[lengths,lengths],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n))
    ex=excluded.loc[excluded.hemisphere.eq(hemi),'ico_node_id'].to_numpy(int)
    dist_med=dijkstra(graph,indices=medial,directed=False,min_only=True)
    dist_ex=dijkstra(graph,indices=ex,directed=False,min_only=True)
    mask=flags.hemisphere.eq(hemi).to_numpy()
    ico=flags.loc[mask,'ico_node_id'].to_numpy(int)
    flags.loc[mask,'distance_to_medial_wall_mm']=dist_med[ico]
    flags.loc[mask,'distance_to_excluded170_mm']=dist_ex[ico]
    print(hemi,n,len(medial),len(ex),flush=True)
flags.to_csv(OUT/'node_location_support.csv',index=False)
rows=[]
for label,sel in [('PC2_negative_CI',flags.PC2_negative_ci),('PC2_other',~flags.PC2_negative_ci),
                  ('PC2_FDR_negative',flags.PC2_negative_ci&(flags.PC2_q_BH_14061<.05))]:
    z=flags.loc[sel]
    rows.append(dict(group=label,n_nodes=len(z),
          median_distance_medial_mm=z.distance_to_medial_wall_mm.median(),
          median_distance_excluded170_mm=z.distance_to_excluded170_mm.median(),
          median_thickness_mm=z.median_thickness_mm.median(),
          median_profile_coverage=z.profile_coverage_fraction.median()))
pd.DataFrame(rows).to_csv(OUT/'location_support_summary.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
