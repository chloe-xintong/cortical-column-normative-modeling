"""Run amended step-2 checks on 100 fixed D0007 ico4 nodes."""
import json
import sys
from pathlib import Path

import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
from analysis_results.figure6_new import run_young_reference as base
from equivolume import beta_equal_area_safe, frustum_volume_fraction, linear_area_volume_fraction

OUT = REPO/'analysis_results/equivolume_check'


def main():
    m=pd.read_csv(REPO/'analysis_results/csf_pve/outputs/subject_manifest_327.csv').set_index('subject_id').loc['D0007']
    nodes=pd.read_csv(base.FIGURE6_ROOT/'ico4_node_metadata.csv')
    nodes=nodes[nodes.hemisphere=='lh'];v=nodes.fsaverage_vertex_id.to_numpy(int)
    with np.load(m.column_lh) as z:
        ids=z['source_vertex_ids'][v];w=z['barycentric_weights'][v]
        valid=z['column_valid'][v];length=z['column_length'][v]
    surf=str(m.freesurfer_subject_dir)+'/surf/lh'
    native_aw=fs.read_morph_data(surf+'.area');native_ap=fs.read_morph_data(surf+'.area.pial')
    aw=(native_aw[ids]*w).sum(1);ap=(native_ap[ids]*w).sum(1)
    selection=np.random.default_rng(20261206).choice(np.where(valid&(aw>0)&(ap>0))[0],100,replace=False)
    aw=aw[selection];ap=ap[selection];length=length[selection]
    target=np.linspace(0,1,21)
    equal_error=max(float(np.max(abs(beta_equal_area_safe(t,aw,aw)-t))) for t in target)
    b=np.stack([beta_equal_area_safe(t,aw,ap) for t in target],axis=1)
    assert equal_error<1e-10
    assert np.all(np.diff(b,axis=1)>=0) and np.all(b[:,0]==0) and np.all(b[:,-1]==1)
    linear_error=float(np.max(abs(linear_area_volume_fraction(b,aw[:,None],ap[:,None])-target)))
    assert linear_error<1e-10,linear_error
    # Solve the alternate truncated-cone model only for descriptive comparison.
    lo=np.zeros_like(b);hi=np.ones_like(b)
    for _ in range(60):
        mid=(lo+hi)/2
        fraction=frustum_volume_fraction(mid,aw[:,None],ap[:,None])
        lo=np.where(fraction<target,mid,lo)
        hi=np.where(fraction>=target,mid,hi)
    cone=(lo+hi)/2
    distance=abs(b-cone)
    frac=distance.ravel();mm=(distance*length[:,None]).ravel()
    result=dict(subject_id='D0007',hemisphere='lh',n_nodes=100,seed=20261206,
                equal_area_max_error=equal_error,linear_area_max_volume_fraction_error=linear_error,
                monotonic_and_endpoints_passed=True,
                cone_minus_linear_depth_abs_median=float(np.median(frac)),
                cone_minus_linear_depth_abs_p95=float(np.quantile(frac,.95)),
                cone_minus_linear_depth_abs_max=float(np.max(frac)),
                cone_minus_linear_mm_median=float(np.median(mm)),
                cone_minus_linear_mm_p95=float(np.quantile(mm,.95)),
                cone_minus_linear_mm_max=float(np.max(mm)))
    (OUT/'formula_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':main()
