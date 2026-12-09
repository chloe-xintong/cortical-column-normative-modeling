"""Exploratory nodewise negative A8 delta and spatial-cluster summary."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from statsmodels.stats.multitest import multipletests
from analysis_results.figure6_modeling import task6
from analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap import support_flags, MIN_YOUNG

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
OUT.mkdir(parents=True,exist_ok=True)
N=2000
draws=np.empty((N,4687,3),dtype=np.float64)
for i in range(N):
    with np.load(ROOT/'a8_bootstrap'/f'draw_{i:04d}.npz') as d:
        assert int(d['draw'])==i and d['delta_teq'].shape==(4687,3)
        draws[i]=d['delta_teq']
# A8 amendment 3 (A8_SUPPORT_RULE_AMENDMENT_2026-12-06.md): poorly supported node cells are missing.
flags=support_flags()
draws[flags]=np.nan
n_used=(~flags).sum(axis=0)[:,None]
point=pd.read_csv(ROOT/'a8_node_delta_bootstrap.csv')
cohort=task6.load(False)
meta=cohort['metadata'].reset_index(drop=True)
graph=cohort['graph']
assert len(point)==len(meta)==graph.shape[0]==4687
neg=np.column_stack([point[f'PC{j}_ci95_high'].to_numpy()<0 for j in range(1,4)])
low=np.column_stack([point[f'PC{j}_ci95_low'].to_numpy() for j in range(1,4)])
high=np.column_stack([point[f'PC{j}_ci95_high'].to_numpy() for j in range(1,4)])
assert np.allclose(np.nanpercentile(draws,2.5,axis=0),low,atol=1e-5)
assert np.allclose(np.nanpercentile(draws,97.5,axis=0),high,atol=1e-5)
lower=(np.sum(draws<=0,axis=0)+1)/(n_used+1)
upper=(np.sum(draws>=0,axis=0)+1)/(n_used+1)
p=np.minimum(1,2*np.minimum(lower,upper))
q=multipletests(p.ravel(),method='fdr_bh')[1].reshape(4687,3)
rows=[];clusters=[]
for j in range(3):
    selected=np.flatnonzero(neg[:,j]);g=graph[selected][:,selected]
    ncomp,labels=connected_components(g,directed=False)
    sizes=np.bincount(labels,minlength=ncomp)
    for k,size in enumerate(sizes):
        ids=selected[labels==k]
        loc=meta.iloc[ids]
        clusters.append(dict(pc=f'PC{j+1}',cluster_id=k+1,size=int(size),
             hemisphere=','.join(sorted(loc.hemisphere.unique())),
             dominant_region=loc.dk_label_name.value_counts().idxmax(),
             n_fdr_q05=int(np.sum(q[ids,j]<.05)),node_positions=','.join(map(str,ids))))
    rows.append(dict(pc=f'PC{j+1}',n_nodes=4687,n_ci_entirely_negative=int(neg[:,j].sum()),
           null_expected_one_sided_95ci_negative=4687*.025,
           n_fdr_q05_negative=int(np.sum(neg[:,j]&(q[:,j]<.05))),
           n_clusters=int(ncomp),largest_cluster_size=int(sizes.max()) if len(sizes) else 0,
           n_singletons=int(np.sum(sizes==1))))
    print(rows[-1],flush=True)
table=meta.copy()
for j in range(3):
    table[f'PC{j+1}_negative_ci']=neg[:,j]
    table[f'PC{j+1}_p_bootstrap']=p[:,j]
    table[f'PC{j+1}_q_BH_14061']=q[:,j]
table.to_csv(OUT/'node_flags.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
pd.DataFrame(clusters).sort_values(['pc','size'],ascending=[True,False]).to_csv(OUT/'clusters.csv',index=False)
(OUT/'metadata.json').write_text(json.dumps(dict(n_draws=N,seed=20261206,
    ci='A8 percentile 95%',fdr='Benjamini-Hochberg over 4687x3 two-sided bootstrap-tail p values',
    p_resolution=2/(N+1),support_rule=f'A8 amendment 3, min distinct young = {MIN_YOUNG}',n_node_draw_cells_missing=int(flags.sum()),null_reference='2.5% of nodes per PC under ideal null; spatial dependence means this is only a reference'),indent=2)+'\n')

if __name__=='__main__':pass
