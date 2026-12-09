"""Summarize fixed R6 OOF losses and the new six-depth OOF losses."""
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'analysis_results/validation_pre_nm/task3/scripts'))
from pre_common import CFG, CONFIG, cohort

REP = {'R-col-mean': ('col-mean', 1), 'R-col-pca-1': ('col-pca-1', 1),
       'R-col-pca-2': ('col-pca-2', 2), 'R-col-pca-3': ('col-pca-3', 3),
       'R-col-pts-6': ('col-pts-6', 6), 'R-col-full': ('col-full', 21)}
ORDER = list(REP)


def main():
    assert json.loads((HERE/'reproduction_check.json').read_text())['passed']
    old = pd.read_csv(REPO/'analysis_results/validation_pre_nm/task3/summary/representations/all_oof_predictions.csv')
    old = old[old.representation.isin(REP) & old.analysis.isin(['primary','thickness_adjusted'])]
    six = pd.concat([pd.read_csv(HERE/'oof_six_depths'/f'repeat_{i:02d}.csv') for i in range(20)], ignore_index=True)
    d = pd.concat([old, six], ignore_index=True)
    assert set(d.representation) == set(REP)
    assert d.groupby(['analysis','representation','subject_id']).repeat.nunique().eq(20).all()
    assert d.groupby(['analysis','representation','repeat']).size().eq(193).all()
    assert len(d) == 2*6*20*193
    old_metrics = pd.read_csv(REPO/'analysis_results/validation_pre_nm/task3/summary/representations/representation_metrics.csv')
    c = cohort()
    assert set(d.subject_id) == set(c.subject_id)
    n = len(c)
    idx = np.random.default_rng(CFG['inference']['bootstrap_seed']).integers(0,n,size=(10000,n))
    results=[]; paired=[]
    for version in ['primary','thickness_adjusted']:
        g=d[d.analysis==version].copy()
        g['se']=(g.prediction-g.age)**2
        g['base_se']=(g.baseline_prediction-g.age)**2
        s=g.groupby(['subject_id','representation'])[['age','se','base_se']].mean()
        loss=s.se.unstack().sort_index()[ORDER]
        base=s.base_se.unstack().sort_index()
        assert np.max(np.ptp(base.to_numpy(),axis=1))<1e-9
        age=s.age.unstack().loc[loss.index].iloc[:,0].to_numpy()
        var=np.var(age); bvar=np.var(age[idx],axis=1)
        b={name:loss[name].to_numpy()[idx].mean(axis=1) for name in ORDER}
        for name in ORDER:
            sub=s.xs(name,level='representation').loc[loss.index]
            est=(sub.base_se-sub.se).mean()/var
            boots=(sub.base_se.to_numpy()[idx].mean(axis=1)-b[name])/bvar
            previous=old_metrics[(old_metrics.analysis==version)&(old_metrics.representation==name)]
            if name != 'R-col-pts-6':
                assert len(previous)==1
                assert abs(est-previous.delta_r2.iloc[0])<1e-12, (version,name,est,previous.delta_r2.iloc[0])
            alpha=g[g.representation==name].drop_duplicates(['repeat','outer_fold']).alpha_at_final_boundary.mean()
            results.append(dict(version=version,representation=REP[name][0],n_depth_features=REP[name][1],delta_r2=est,
                                ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),
                                below_variance_threshold=name in ['R-col-pca-1','R-col-pca-2'],
                                alpha_at_grid_edge_fraction=alpha))
            for ref in ['R-col-mean','R-col-full']:
                dif=(loss[ref]-loss[name]).mean()/var
                bd=(b[ref]-b[name])/bvar
                paired.append(dict(version=version,representation=REP[name][0],reference=REP[ref][0],diff=dif,
                                   ci_low=np.quantile(bd,.025),ci_high=np.quantile(bd,.975)))
    res=pd.DataFrame(results); pairs=pd.DataFrame(paired)
    res.to_csv(HERE/'depth_series_results.csv',index=False,float_format='%.15g')
    pairs.to_csv(HERE/'depth_series_paired.csv',index=False,float_format='%.15g')
    config_hash=hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    meta=dict(git_hash=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),config_hash=config_hash,
              seed=CFG['seed'],bootstrap_seed=CFG['inference']['bootstrap_seed'],n_subjects=n,
              run_time=datetime.now(ZoneInfo('America/New_York')).isoformat())
    (HERE/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    plot(res)
    check=json.loads((HERE/'reproduction_check.json').read_text())
    lines=['# Depth dimension series','',(HERE/'PLAN.md').read_text().strip(),'','## Reproduction check','',
           f"R6 full-column primary OOF ({check['repeats']} repeats): maximum absolute difference {check['max_absolute_oof_difference']:.3g} across {check['n_subjects']} subjects; threshold < 1e-8: passed.",
           f"Recomputed primary full-column pooled delta R² {check['delta_r2']:.6f}; stored R6 {check['stored_delta_r2']:.6f} (same to six decimal places).",
           'Thickness adjusted full-column pooled delta R² from stored OOF: '+f"{res[(res.version=='thickness_adjusted')&(res.representation=='col-full')].delta_r2.iloc[0]:.6f}.",
           'Pooled R6 values were recomputed from its fixed OOF files and checked against the stored representation metrics.','','## Results','',
           res.round(6).to_markdown(index=False),'','## Paired differences','',pairs.round(6).to_markdown(index=False),'',
           'Intervals use 10,000 paired subject bootstrap draws with seed 20261202; losses are averaged across 20 repeats before resampling. No p values are calculated.','']
    (HERE/'README.md').write_text('\n'.join(lines))


def plot(res):
    labels=['Column mean (1)','PCA-1','PCA-2','PCA-3','6 depths','21 depths']
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),sharey=True,constrained_layout=True)
    low=min(res.ci_low.min(),0);high=res.ci_high.max()
    pad=(high-low)*.08
    for ax,version,title in zip(axs,['primary','thickness_adjusted'],['Primary','Thickness adjusted']):
        q=res[res.version==version].set_index('representation').loc[[REP[k][0] for k in ORDER]]
        y=q.delta_r2.to_numpy();lo=q.ci_low.to_numpy();hi=q.ci_high.to_numpy()
        ax.axhline(y[-1],color='#777777',ls='--',lw=1)
        for i in range(6):
            face='white' if i in [1,2] else '#236B8E'
            ax.errorbar(i,y[i],yerr=[[y[i]-lo[i]],[hi[i]-y[i]]],fmt='o',color='#236B8E',
                        markerfacecolor=face,markersize=6,capsize=3,lw=1.4)
        ax.set_xticks(range(6),labels,rotation=35,ha='right')
        ax.set_xlim(-.4,5.4);ax.set_ylim(low-pad,high+pad)
        ax.set_title(title);ax.set_ylabel('ΔR² over covariates')
        ax.spines[['top','right']].set_visible(False)
    fig.text(.5,-.02,'Descriptive comparison, not part of the pre-specified family. N = 193; 10,000 subject bootstrap draws.\nOpen markers: PCA-1 and PCA-2 below the 95% variance threshold.',ha='center',va='top',fontsize=8)
    for ext in ['pdf','svg','png']:
        fig.savefig(HERE/f'FigS4_depth_series.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    main()
