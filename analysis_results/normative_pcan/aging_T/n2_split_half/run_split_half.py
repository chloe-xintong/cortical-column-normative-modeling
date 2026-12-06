"""Exploratory A8 negative-PC2 split-half check on disjoint CN samples."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import pca_n, task4, v4z
from analysis_results.normative_pcan.aging_T.run_a8_bootstrap import align_basis
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
SEED=20261206

def main():
    c=v4z.cohort(False)
    ids=np.asarray(c['ids']);age=np.asarray(c['age']);older=np.asarray(c['older'])
    assert len(ids)==193 and older.sum()==156 and len(set(ids))==193
    rng=np.random.default_rng(SEED)
    split=np.full(len(ids),-1,dtype=int)
    # Within young and decade age strata, balance the two disjoint groups.
    strata=[]
    for i,(a,is_old) in enumerate(zip(age,older)):
        strata.append(('older' if is_old else 'young',int(a//10)))
    for stratum in sorted(set(strata)):
        idx=np.flatnonzero(np.array([s==stratum for s in strata]))
        idx=rng.permutation(idx)
        counts=np.bincount(split[split>=0],minlength=2)
        first=int(np.argmin(counts))
        split[idx]=(np.arange(len(idx))+first)%2
    assert (split>=0).all() and abs(int(np.bincount(split)[0])-int(np.bincount(split)[1]))<=1
    pd.DataFrame({'subject_id':ids,'age':age,'older':older,'split':split}).to_csv(OUT/'split_membership.csv',index=False)

    ly=task4.transform_profiles(c['y'],'log')
    frozen=pd.read_csv(ROOT.parent.parent/'figure6_modeling/outputs/pca_n/basis_loadings.csv')[['PC1','PC2','PC3']].to_numpy()
    frozen[:,1]*=-1
    full=pd.read_csv(ROOT/'a8_node_delta_bootstrap.csv')
    target=(full['PC2_ci95_high'].to_numpy()<0)
    assert len(target)==4687
    rows=[];result=[]
    for group in (0,1):
        sample=np.flatnonzero(split==group)
        young=sample[~older[sample]]
        mu=pca_n.node_mean(ly[young])
        basis,_=pca_n.pca_basis(ly[young]-mu)
        basis=align_basis(basis,frozen)
        scores=ly@basis
        knots=v4z.spline_knots(age[sample])
        fit=v4z.fit_candidate(scores[sample],v4z.design(c,sample,'Z2',knots),age[sample],c['weights'],hetero=True,scale='raw')
        with np.errstate(invalid='ignore'):
            thickness=np.nanmean(c['thick'][sample],axis=0)
            sd=np.nanstd(scores[young],axis=0,ddof=1)
        means,_,_=task4.predict_depths(fit['fit'],fixed_design(np.array([55.,75.]),thickness,knots))
        delta=means[1]-means[0]
        with np.errstate(divide='ignore',invalid='ignore'):
            teq=delta/sd
        pc2=teq[:,1]
        finite=np.isfinite(pc2)
        if finite.sum()<4000:
            raise RuntimeError(f'Too few finite PC2 nodes in split {group}: {finite.sum()}')
        result.append(pc2)
        rows.append({'split':group,'n_total':len(sample),'n_young':len(young),'n_older':int(older[sample].sum()),
                     'n_finite_pc2_all_nodes':int(finite.sum()),'n_finite_pc2_full_CI_negative_nodes':int((finite&target).sum()),
                     'n_negative_pc2_all_nodes':int((pc2<0).sum()),
                     'n_negative_pc2_full_CI_negative_nodes':int((pc2[target]<0).sum()),
                     'n_full_CI_negative_nodes':int(target.sum()),
                     'fraction_negative_pc2_full_CI_negative_nodes':float((pc2[finite&target]<0).mean()) if (finite&target).any() else None,
                     'median_pc2_delta_T_full_CI_negative_nodes':float(np.median(pc2[finite&target])) if (finite&target).any() else None})
        print(rows[-1],flush=True)
    arr=np.column_stack(result)
    both=(arr<0).all(axis=1);joint_finite=np.isfinite(arr).all(axis=1)
    pd.DataFrame({'node_position':np.arange(4687),'full_PC2_CI_negative':target,
                  'split0_PC2_delta_T_equivalent':arr[:,0],
                  'split1_PC2_delta_T_equivalent':arr[:,1],
                  'both_splits_negative':both}).to_csv(OUT/'node_split_half.csv',index=False)
    summary={'seed':SEED,'stratification':'young/older x age decade, random within each stratum',
             'target_definition':'full-sample A8 PC2 percentile CI upper bound < 0; exploratory selected set',
             'groups':rows,'n_full_CI_negative_both_splits':int((target&both).sum()),
             'fraction_full_CI_negative_both_splits':float(both[target&joint_finite].mean()) if (target&joint_finite).any() else None,
             'n_full_CI_negative_joint_finite':int((target&joint_finite).sum()),
             'n_both_splits_negative_all_nodes':int(both.sum()),
             'correlation_split_PC2_delta_T_all_nodes':float(np.corrcoef(arr[joint_finite].T)[0,1])}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)

if __name__=='__main__':main()
