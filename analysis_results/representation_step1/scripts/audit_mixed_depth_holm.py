"""Independent audit of mixed-depth bootstrap tails and all 38 Holm inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/summary_mixed_depth_paired'


def main():
    result=pd.read_csv(OUT/'paired_delta_r2_comparisons.csv')
    assert len(result)==38
    names=['R-reg-mean','R-reg-prof','R-col-mean','R-col-full']+[f'R-col-pca-{k}' for k in range(1,5)]+['R-contrast']
    expected=[]
    for analysis in ['primary','thickness_adjusted']:
        for reference in ['R-reg-mean','R-reg-prof']:
            for name in names:
                if name==reference or (reference=='R-reg-prof' and name=='R-reg-mean'):continue
                expected.append((analysis,name,reference,'superiority'))
        expected.extend((analysis,f'R-col-pca-{k}','R-col-full','noninferiority') for k in range(1,5))
    keys=['analysis','representation','reference','test']
    assert set(expected)==set(result[keys].itertuples(index=False,name=None))
    paths=[ROOT/f'outputs/{s}/all_oof_predictions.csv' for s in ['summary_expanded','summary_depth2080']]
    full,middle=[pd.read_csv(p) for p in paths]
    data=pd.concat([full,middle[middle.representation.eq('R-contrast')]],ignore_index=True)
    samples=np.random.default_rng(20261202).integers(0,196,size=(10000,196))
    fresh=[]
    for analysis in ['primary','thickness_adjusted']:
        d=data[data.analysis.eq(analysis)].copy()
        d['squared_loss']=(d.prediction-d.age)**2
        subject=d.groupby(['subject_id','representation']).agg(age=('age','first'),loss=('squared_loss','mean'))
        loss=subject.loss.unstack('representation').sort_index()
        age=subject.age.unstack('representation').loc[loss.index,'R-reg-mean'].to_numpy()
        v=np.var(age);vb=np.var(age[samples],axis=1)
        boots={n:loss[n].to_numpy()[samples].mean(axis=1) for n in loss.columns}
        for row in result[result.analysis.eq(analysis)].itertuples():
            draws=(boots[row.reference]-boots[row.representation])/vb
            estimate=(loss[row.reference]-loss[row.representation]).mean()/v
            lo,hi=np.quantile(draws,[.025,.975])
            count=int(np.count_nonzero(draws<=row.margin))
            p=(1+count)/10001
            assert np.isclose(estimate,row.delta_r2_difference,atol=1e-14,rtol=0)
            assert np.allclose([lo,hi],[row.ci_low,row.ci_high],atol=1e-14,rtol=0)
            assert np.isclose(p,row.p_bootstrap,atol=1e-14,rtol=0)
            fresh.append(dict(zip(keys,[getattr(row,k) for k in keys]),bootstrap_tail_count=count,p_recomputed=p))
    audit=result.merge(pd.DataFrame(fresh),on=keys,validate='one_to_one')
    audit=audit.sort_values('p_holm_input',kind='stable').reset_index(drop=True)
    audit['rank']=np.arange(1,39)
    audit['multiplier']=39-audit['rank']
    audit['holm_before_cumulative_max']=audit.multiplier*audit.p_holm_input
    audit['holm_manual']=np.minimum(1,np.maximum.accumulate(audit.holm_before_cumulative_max))
    audit['holm_statsmodels']=multipletests(audit.p_holm_input,method='holm')[1]
    assert np.allclose(audit.holm_manual,audit.holm_statsmodels,atol=1e-14,rtol=0)
    assert np.allclose(audit.holm_manual,audit.p_holm_38,atol=1e-14,rtol=0)
    audit.to_csv(OUT/'holm_audit_all_38.csv',index=False)
    meta={'status':'passed','family_size':38,'raw_p_recomputed_from_predictions':True,
          'all_point_estimates_and_CIs_reproduced':True,'manual_holm_equals_statsmodels':True,
          'published_holm_values_reproduced':True,'actual_p_method':'one-sided uncentered percentile bootstrap tail (1 + count(draw <= margin))/(B+1)',
          'documentation_correction':'Previous centered-null wording was incorrect: draw-estimate <= margin-estimate cancels to draw <= margin. Numerical values unchanged.'}
    (OUT/'holm_audit_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    select=audit[audit.analysis.eq('primary')&audit.reference.eq('R-reg-mean')]
    print(select[['representation','p_bootstrap','rank','multiplier','p_holm_38','bootstrap_tail_count']].sort_values('p_bootstrap').to_string(index=False))


if __name__=='__main__':main()
