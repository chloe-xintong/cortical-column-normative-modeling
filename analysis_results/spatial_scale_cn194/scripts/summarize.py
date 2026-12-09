"""Validate complete shared OOF coverage, paired inference, and diagnostics."""
import json
import time

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import ROOT, CONFIG, SCALES, cohort, digest


def ci(a, level=.95):
    return np.quantile(a, [(1-level)/2, 1-(1-level)/2])


def md_table(frame):
    def fmt(x):
        return f'{x:.6f}' if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(frame.columns)+' |', '| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])


def read_complete_models():
    frames=[]
    for trans in ['log','raw']:
        for scale in SCALES:
            for repeat in range(20):
                path=ROOT/f'outputs/models/{trans}/{scale}/repeat_{repeat:02d}'
                meta=json.loads((path/'run_metadata.json').read_text())
                assert meta['status']=='complete' and meta['config_sha256']==digest(CONFIG)
                d=pd.read_csv(path/'oof_predictions.csv')
                assert set(d.analysis)=={'primary','thickness_adjusted'}
                assert len(d)==388 and not d.duplicated(['analysis','subject_id']).any()
                assert d.scale.eq(scale).all() and d.md_transform.eq(trans).all() and d.repeat.eq(repeat).all()
                frames.append(d)
    data=pd.concat(frames,ignore_index=True)
    assert len(data)==2*8*20*2*194
    keys=['analysis','repeat','subject_id']
    assert not data.duplicated(keys+['md_transform','scale']).any()
    for col in ['age','outer_fold','baseline_prediction']:
        assert data.groupby(keys)[col].nunique().eq(1).all(),col
    for (analysis,trans),group in data.groupby(['analysis','md_transform']):
        assert group.groupby(['scale','subject_id']).repeat.nunique().eq(20).all()
    data['se']=(data.prediction-data.age)**2
    data['ae']=abs(data.prediction-data.age)
    data['base_se']=(data.baseline_prediction-data.age)**2
    return data


def centered_p(draws, estimate, bound, alternative):
    error=draws-estimate
    tail=error<=bound-estimate if alternative=='greater' else error>=bound-estimate
    return (1+np.count_nonzero(tail))/(len(draws)+1)


def summarize_diagnostics(data,samples):
    frames=[]
    for path in sorted((ROOT/'outputs/diagnostics').glob('*/repeat_*/oof_predictions.csv')):
        meta=json.loads(path.with_name('run_metadata.json').read_text())
        assert meta['status']=='complete' and meta['config_sha256']==digest(CONFIG)
        frames.append(pd.read_csv(path))
    if len(frames)!=201:
        raise RuntimeError(f'Expected 201 diagnostic runs; got {len(frames)}')
    diagnostic=pd.concat(frames,ignore_index=True)
    assert not diagnostic.duplicated(['variant','repeat','subject_id']).any()
    # Explicit single-repeat summaries quantify observed partition sensitivity;
    # they do not estimate the expected benefit of repeating CV.
    base=data[data.analysis.eq('primary')&data.scale.eq('ico4')].copy()
    base['variant']=np.where(base.md_transform.eq('log'),'unified_log','unified_raw')
    repeat0=base[base.repeat.eq(0)].assign(variant=lambda d:d.variant+'_repeat0')
    d=pd.concat([base,repeat0,diagnostic],ignore_index=True)
    d['se']=(d.prediction-d.age)**2;d['ae']=abs(d.prediction-d.age)
    d['base_se']=(d.baseline_prediction-d.age)**2
    rows=[];subject={}
    for variant,g in d.groupby('variant'):
        s=g.groupby('subject_id')[['age','se','ae','base_se']].mean().sort_index()
        assert len(s)==194
        subject[variant]=s
        v=np.var(s.age)
        rows.append(dict(variant=variant,repeats=g.repeat.nunique(),mae=s.ae.mean(),r2=1-s.se.mean()/v,
                         delta_r2=(s.base_se-s.se).mean()/v))
    metrics=pd.DataFrame(rows)
    contrasts=[]
    definitions=[('unified_raw','unified_log'),('unified_log_repeat0','unified_log'),
                 ('unified_raw_repeat0','unified_raw'),('intercept_only','unified_log'),
                 ('old_alpha','unified_log'),('old_split','unified_log_repeat0'),
                 ('median_imputation','unified_log'),('inner_mae','unified_log')]
    definitions += [(f'raw_{band}',f'log_{band}') for band in ['pial','middle','white']]
    for name,ref in definitions:
        a,b=subject[name],subject[ref]
        assert a.index.equals(b.index)
        if 'repeat0' not in name and 'repeat0' not in ref and name!='old_split':
            one=d[d.variant.eq(name)].set_index(['repeat','subject_id']).sort_index()
            two=d[d.variant.eq(ref)].set_index(['repeat','subject_id']).sort_index()
            assert one.index.equals(two.index)
            assert np.array_equal(one.outer_fold,two.outer_fold)
        v=np.var(a.age.to_numpy()[samples],axis=1)
        for metric,diff in [('r2_difference',b.se-a.se),('mae_difference_years',a.ae-b.ae)]:
            estimate=diff.mean()/(np.var(a.age) if metric=='r2_difference' else 1)
            draws=diff.to_numpy()[samples].mean(axis=1)/(v if metric=='r2_difference' else 1)
            lo,hi=ci(draws)
            contrasts.append(dict(variant=name,reference=ref,metric=metric,estimate=estimate,ci_low=lo,ci_high=hi))
    out=ROOT/'outputs/summary'
    metrics.to_csv(out/'ico4_diagnostic_metrics.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'ico4_diagnostic_paired_differences.csv',index=False)
    return metrics,pd.DataFrame(contrasts)


def main():
    started=time.time(); out=ROOT/'outputs/summary';out.mkdir(exist_ok=True)
    data=read_complete_models()
    c=cohort().sort_values('subject_id')
    age=c.age_at_scan.to_numpy(float)
    samples=np.random.default_rng(20261202).integers(0,194,size=(10000,194))
    variance=np.var(age);vboot=np.var(age[samples],axis=1)
    metrics=[];contrasts=[];stores={}
    for (analysis,trans),d in data.groupby(['analysis','md_transform']):
        s=d.groupby(['subject_id','scale'])[['age','se','ae','base_se']].mean()
        values={col:s[col].unstack('scale').loc[c.subject_id,SCALES] for col in ['se','ae','base_se']}
        boot={col:np.column_stack([values[col][name].to_numpy()[samples].mean(axis=1) for name in SCALES]) for col in values}
        stores[(analysis,trans)]=(values,boot)
        for j,name in enumerate(SCALES):
            point=(values['base_se'][name]-values['se'][name]).mean()/variance
            dr=(boot['base_se'][:,j]-boot['se'][:,j])/vboot
            lo,hi=ci(dr);ml,mh=ci(boot['ae'][:,j]);rl,rh=ci(1-boot['se'][:,j]/vboot)
            metrics.append(dict(analysis=analysis,md_transform=trans,scale=name,delta_r2=point,
                delta_r2_ci_low=lo,delta_r2_ci_high=hi,mae=values['ae'][name].mean(),mae_ci_low=ml,mae_ci_high=mh,
                r2=1-values['se'][name].mean()/variance,r2_ci_low=rl,r2_ci_high=rh))
            if name=='ico4':continue
            i=SCALES.index('ico4')
            estimate=(values['se']['ico4']-values['se'][name]).mean()/variance
            draws=(boot['se'][:,i]-boot['se'][:,j])/vboot
            lo,hi=ci(draws);l90,h90=ci(draws,.90)
            p=(1+np.count_nonzero(abs(draws-estimate)>=abs(estimate)))/(len(draws)+1)
            ml,mh=ci(boot['ae'][:,j]-boot['ae'][:,i])
            contrasts.append(dict(analysis=analysis,md_transform=trans,scale=name,reference='ico4',test='two_sided_difference',
                delta_r2_difference=estimate,ci_low=lo,ci_high=hi,ci90_low=l90,ci90_high=h90,
                mae_difference=values['ae'][name].mean()-values['ae']['ico4'].mean(),mae_ci_low=ml,mae_ci_high=mh,
                p_bootstrap=p,p_lower=np.nan,p_upper=np.nan))
            if name=='ico5':
                pl=centered_p(draws,estimate,-.01,'greater');pu=centered_p(draws,estimate,.01,'less')
                contrasts.append(dict(contrasts[-1],test='equivalence_margin_0.01',p_bootstrap=max(pl,pu),p_lower=pl,p_upper=pu))
    contrasts=pd.DataFrame(contrasts);assert len(contrasts)==32
    contrasts['p_holm_32']=multipletests(contrasts.p_bootstrap,method='holm')[1]
    iseq=contrasts.test.eq('equivalence_margin_0.01')
    contrasts['criterion_passed']=(contrasts.p_holm_32<.05)&np.where(iseq,(contrasts.ci90_low>-.01)&(contrasts.ci90_high<.01),
        (contrasts.ci_low>0)|(contrasts.ci_high<0))
    metrics=pd.DataFrame(metrics)
    repeat=[]
    for key,d in data.groupby(['analysis','md_transform','scale','repeat']):
        repeat.append(dict(zip(['analysis','md_transform','scale','repeat'],key),mae=d.ae.mean(),
                           delta_r2=(d.base_se-d.se).mean()/np.var(d.age)))
    pd.DataFrame(repeat).to_csv(out/'repeat_metrics.csv',index=False)
    pars=data.drop_duplicates(['analysis','md_transform','scale','repeat','outer_fold'])
    pars.to_csv(out/'fold_parameters.csv',index=False)
    diagnostic_metrics,diagnostic_contrasts=summarize_diagnostics(data,samples)
    # CN194 is genuinely refitted. Only IDs/fold assignments should match CN196.
    original=pd.read_csv(ROOT.parent/'spatial_scale_unified/outputs/summary/all_oof_predictions.csv')
    original=original[~original.subject_id.isin(['D0271','D0285'])]
    keys=['analysis','md_transform','scale','repeat','subject_id']
    a=data.set_index(keys).sort_index();b=original.set_index(keys).sort_index()
    assert a.index.equals(b.index)
    assert np.array_equal(a.outer_fold,b.outer_fold)
    assert set(data.subject_id)==set(c.subject_id)
    assert not set(data.subject_id)&{'D0271','D0285'}
    from common import splits
    for trans in ['log','raw']:
        for scale in SCALES:
            for repeat in range(20):
                records=json.loads((ROOT/f'outputs/models/{trans}/{scale}/repeat_{repeat:02d}/splits.json').read_text())
                for record in records:
                    tr,te,inner=splits(cohort(),repeat,record['outer_fold'])
                    fixed=cohort()
                    assert record['train_ids']==fixed.subject_id.iloc[tr].tolist()
                    assert record['test_ids']==fixed.subject_id.iloc[te].tolist()
                    for saved,(it,iv) in zip(record['inner'],inner):
                        assert saved['train_ids']==fixed.subject_id.iloc[it].tolist()
                        assert saved['validation_ids']==fixed.subject_id.iloc[iv].tolist()
    metrics.to_csv(out/'representation_metrics.csv',index=False)
    contrasts.to_csv(out/'paired_delta_r2_vs_ico4.csv',index=False)
    data.to_csv(out/'all_oof_predictions.csv',index=False)
    plot_results(metrics, contrasts, out)
    report=['# Unified spatial-scale age prediction', '',
        'CN194; full 0–100% 21-depth profiles; original CN196 20-repeat nested 5×5 fold assignments retained after excluding D0271/D0285; all models refitted; log MD primary, raw MD sensitivity. Training-only mean imputation, unpenalized sex/protocol/coverage covariates, residual standardization; mandatory thickness sensitivity. 29-point alpha grid 10^-6 to 10^8, selected by pooled inner-validation MSE.', '',
        'All differences are candidate − ico4; positive ΔR² differences favor the candidate. Paired subject bootstrap uses 10,000 common draws of mean subject losses across repeats, recalculating age variance each draw. No repeat or fold is treated as an independent participant. CIs condition on the fixed fitted OOF predictions.', '',
        '## Primary log MD', '',md_table(metrics[metrics.analysis.eq('primary')&metrics.md_transform.eq('log')]),'',
        md_table(contrasts[contrasts.analysis.eq('primary')&contrasts.md_transform.eq('log')]),'',
        '## Raw MD sensitivity and thickness sensitivity', '',md_table(metrics), '',md_table(contrasts),'',
        '## Interpretation and multiplicity', '',
        '95% and 90% intervals are pointwise percentile intervals. A fixed 32-test Holm family includes 7 two-sided comparisons and 1 ico5-vs-ico4 TOST equivalence test for each transform × covariate analysis. TOST margins were user-confirmed before viewing these results: (−0.01,+0.01) ΔR². Equivalence requires 90% CI strictly inside the margins and Holm-adjusted max(one-sided p values)<0.05; nonsignificance of a difference is insufficient. CI inclusion of zero does not imply equality. Two-sided difference p values use centered bootstrap-error tails; equivalence p values use percentile boundary tails (not a null-centered test); both use plus-one correction.', '',
        'DK/Schaefer parcel pooling and ico/full column sampling differ in both spatial aggregation and sampling density. “Plateau after ico4” is only supported to the prespecified tolerance for the tested ico4-to-ico5 step if equivalence passes; it does not establish equivalence to every finer scale.', '',
        '## ico4 diagnostics (descriptive)', '',md_table(diagnostic_metrics),'',md_table(diagnostic_contrasts),'',
        'Single-repeat diagnostics report split variability for repeat 0, not a causal benefit of repeating CV. Old-split comparison changes only the split relative to unified repeat 0. Intercept-only changes the covariate baseline too, so compare absolute R² and MAE, not ΔR² across those variants. Each other setting changes alone; effects need not add because settings can interact. Additional one-factor diagnostics isolate median imputation and mean-fold inner MAE selection used by old Fig5. Pial=0–15%, middle=20–80%, white=85–100%; raw-log differences are compared within each identical band. These results can locate an association with boundary depths but cannot establish CSF contamination as its cause.', '',
        '## Supersession', '',
        'This unified analysis supersedes the legacy Figure5 age-prediction numbers for manuscript reporting. Historical raw-MD single-split results remain archived for provenance only. This is a new analysis fixed after earlier results were seen, not an original blind preregistration. All outer and inner split IDs were verified against the CN196 splits after the two exclusions. Predictions were refitted, not copied or subset from CN196.', '']
    (ROOT/'RESULTS.md').write_text('\n'.join(report))
    (out/'run_metadata.json').write_text(json.dumps({'status':'complete','config_sha256':digest(CONFIG),
        'source_sha256':digest(__file__),'original_nested_split_IDs_preserved':True,'source_exclusions_verified':True,'models_refitted':True,'pairing_checked':True,
        'holm_family_size':32,'diagnostic_plan_sha256':digest(ROOT/'diagnostic_plan.json'),'elapsed_seconds':time.time()-started},indent=2)+'\n')
    print(contrasts[contrasts.analysis.eq('primary')&contrasts.md_transform.eq('log')].to_string(index=False))


def plot_results(metrics, contrasts, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    labels=['DK','Schaefer\n100','Schaefer\n200','Schaefer\n400','ico3','ico4','ico5','Full\nfsaverage']
    for trans,color,offset in [('log','#2166ac',-.10),('raw','#b35806',.10)]:
        m=metrics[metrics.analysis.eq('primary')&metrics.md_transform.eq(trans)].set_index('scale').loc[SCALES]
        x=np.arange(len(m))+offset
        axes[0].errorbar(x,m.delta_r2,yerr=[m.delta_r2-m.delta_r2_ci_low,m.delta_r2_ci_high-m.delta_r2],
            fmt='o',capsize=3,color=color,label=f'{trans} MD')
        cs=contrasts[contrasts.analysis.eq('primary')&contrasts.md_transform.eq(trans)&contrasts.test.eq('two_sided_difference')].set_index('scale')
        order=[s for s in SCALES if s!='ico4']; cs=cs.loc[order]
        x=np.array([SCALES.index(s) for s in order])+offset
        axes[1].errorbar(x,cs.delta_r2_difference,yerr=[cs.delta_r2_difference-cs.ci_low,cs.ci_high-cs.delta_r2_difference],
            fmt='o',capsize=3,color=color,label=f'{trans} MD')
    axes[1].axhspan(-.01,.01,color='gray',alpha=.15,label='Prespecified equivalence band')
    axes[1].axhline(0,color='gray',lw=.8)
    axes[0].set_ylabel('OOF ΔR² relative to covariates')
    axes[1].set_ylabel('Paired ΔR² difference (candidate − ico4)')
    for ax in axes:
        ax.set_xticks(np.arange(len(SCALES)),labels,fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('CN194 · 20 repeated nested folds · pointwise 95% subject-bootstrap CI',fontsize=11)
    fig.tight_layout()
    fig.savefig(out/'spatial_scale_comparison.png',dpi=200)
    fig.savefig(out/'spatial_scale_comparison.pdf')
    plt.close(fig)


if __name__=='__main__':main()
