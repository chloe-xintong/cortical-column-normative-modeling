"""20–80% depth amendment with log-MD contrast, delta-R2 and Holm38."""
import json
import platform
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from prepare_inputs import ROOT, FEATURE, digest
from run_depth2080 import NAMES

ANALYSES = ['primary','thickness_adjusted']
REFERENCES = ['R-reg-mean','R-reg-prof']
FEATURES = dict(zip(NAMES,[68,884,4687,60931,4687,9374,14061,18748,60931,4687]))


def family():
    """15 superiority + 4 noninferiority per analysis; no reversed duplicate."""
    tests = []
    for analysis in ANALYSES:
        for reference in REFERENCES:
            for name in NAMES:
                if name in [reference,'R-col-pca-full']:
                    continue
                if reference=='R-reg-prof' and name=='R-reg-mean':
                    continue
                tests.append((analysis,name,reference,'superiority',0.))
        for k in range(1,5):
            tests.append((analysis,f'R-col-pca-{k}','R-col-full','noninferiority',-.01))
    assert len(tests)==38 and len(set(tests))==38
    return tests


def table(frame):
    def cell(v):
        if isinstance(v,(float,np.floating)):
            return f'{v:.5f}' if np.isfinite(v) else 'NA'
        return str(v).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def summarize():
    started = time.time()
    source,out = ROOT/'outputs/ridge_depth2080',ROOT/'outputs/summary_depth2080'
    out.mkdir(parents=True,exist_ok=True)
    config_path = ROOT/'config_depth2080.json'
    config_hash = digest(config_path)
    files = [source/f'oof_repeat_{r:02d}.csv' for r in range(20)]
    data = pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert len(data)==78400 and not data.duplicated(['analysis','repeat','subject_id','representation']).any()
    for repeat in range(20):
        meta = json.loads((source/f'run_metadata_repeat_{repeat:02d}.json').read_text())
        assert meta['config_sha256']==config_hash
    data['ae'],data['se'] = abs(data.prediction-data.age),(data.prediction-data.age)**2
    data['base_ae'],data['base_se'] = abs(data.baseline_prediction-data.age),(data.baseline_prediction-data.age)**2
    identity = data.pivot(index=['analysis','repeat','subject_id'],columns='representation',values='prediction')
    identity_error = float(abs(identity['R-col-full']-identity['R-col-pca-full']).max())
    assert identity_error < 1e-10
    fold = data.drop_duplicates(['analysis','repeat','outer_fold','representation'])
    fold.to_csv(out/'fold_parameters.csv',index=False)
    data.to_csv(out/'all_oof_predictions.csv',index=False)
    repeats = []
    for (analysis,repeat,name),d in data.groupby(['analysis','repeat','representation']):
        v = np.var(d.age)
        repeats.append({'analysis':analysis,'repeat':repeat,'representation':name,
                        'delta_r2':(d.base_se-d.se).mean()/v,'r2':1-d.se.mean()/v,'mae':d.ae.mean()})
    repeats = pd.DataFrame(repeats)
    repeats.to_csv(out/'repeat_metrics.csv',index=False)
    samples = np.random.default_rng(20261202).integers(0,196,size=(10000,196))
    stores,metrics = {},[]
    for analysis in ANALYSES:
        subject = data[data.analysis.eq(analysis)].groupby(['subject_id','representation'])[['age','ae','se','base_se','base_ae']].mean()
        age = subject.xs('R-reg-mean',level='representation').age.to_numpy()
        variance,vboot = np.var(age),np.var(age[samples],axis=1)
        values = {col:subject[col].unstack('representation')[NAMES].to_numpy() for col in ['ae','se','base_se','base_ae']}
        boot = {col:np.column_stack([values[col][:,j][samples].mean(axis=1) for j in range(len(NAMES))]) for col in values}
        stores[analysis] = {'values':values,'boot':boot,'variance':variance,'vboot':vboot}
        for j,name in enumerate(NAMES):
            f = fold[fold.analysis.eq(analysis)&fold.representation.eq(name)]
            r = repeats[repeats.analysis.eq(analysis)&repeats.representation.eq(name)]
            dr = (boot['base_se'][:,j]-boot['se'][:,j])/vboot
            metrics.append({'analysis':analysis,'representation':name,'features':FEATURES[name],
                            'delta_r2':(values['base_se'][:,j]-values['se'][:,j]).mean()/variance,
                            'delta_r2_ci_low':np.quantile(dr,.025),'delta_r2_ci_high':np.quantile(dr,.975),
                            'delta_r2_repeat_sd':r.delta_r2.std(),'r2':1-values['se'][:,j].mean()/variance,
                            'mae':values['ae'][:,j].mean(),'mae_ci_low':np.quantile(boot['ae'][:,j],.025),
                            'mae_ci_high':np.quantile(boot['ae'][:,j],.975),'mae_repeat_sd':r.mae.std(),
                            'covariate_baseline_mae':values['base_ae'][:,j].mean(),
                            'variance_gate_all_folds':bool(f.variance_gate_passed.all()),
                            'alpha_lower_fraction':f.alpha_at_lower.mean(),'alpha_upper_fraction':f.alpha_at_upper.mean()})
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out/'representation_metrics.csv',index=False)
    contrasts,aux = [],[]
    for analysis,name,reference,test,margin in family():
        s = stores[analysis];v,b = s['values'],s['boot'];j,i = NAMES.index(name),NAMES.index(reference)
        estimate = (v['se'][:,i]-v['se'][:,j]).mean()/s['variance']
        bootdiff = (b['se'][:,i]-b['se'][:,j])/s['vboot']
        p = (1+np.sum(bootdiff-estimate >= estimate-margin))/10001
        eligible = bool(metrics.loc[metrics.analysis.eq(analysis)&metrics.representation.eq(name),'variance_gate_all_folds'].iloc[0])
        contrasts.append({'analysis':analysis,'representation':name,'reference':reference,'test':test,'margin':margin,
                          'delta_r2_difference':estimate,'ci_low':np.quantile(bootdiff,.025),'ci_high':np.quantile(bootdiff,.975),
                          'eligible':eligible,'p_bootstrap':p,'p_holm_input':p if eligible else 1.})
        if test=='superiority':
            mae = (v['ae'][:,j]-v['ae'][:,i]).mean()
            bootmae = b['ae'][:,j]-b['ae'][:,i]
            aux.append({'analysis':analysis,'representation':name,'reference':reference,'mae_difference':mae,
                        'ci_low':np.quantile(bootmae,.025),'ci_high':np.quantile(bootmae,.975)})
    contrasts = pd.DataFrame(contrasts)
    contrasts['p_holm_38'] = multipletests(contrasts.p_holm_input,method='holm')[1]
    contrasts['criterion_passed'] = contrasts.eligible&(contrasts.ci_low>contrasts.margin)&(contrasts.p_holm_38<.05)
    contrasts.to_csv(out/'primary_delta_r2_comparisons.csv',index=False)
    pd.DataFrame(aux).to_csv(out/'auxiliary_mae_comparisons.csv',index=False)
    attenuation = []
    for candidate in ['R-col-pca-3','R-contrast']:
        for reference in REFERENCES:
            i,j = NAMES.index(reference),NAMES.index(candidate)
            points,boots = {},{}
            for analysis in ANALYSES:
                s = stores[analysis];v,b = s['values'],s['boot']
                points[analysis] = [(v['se'][:,i]-v['se'][:,j]).mean()/s['variance'],(v['ae'][:,i]-v['ae'][:,j]).mean()]
                boots[analysis] = [(b['se'][:,i]-b['se'][:,j])/s['vboot'],b['ae'][:,i]-b['ae'][:,j]]
            for pos,metric in enumerate(['delta_r2_advantage','mae_advantage_years']):
                a,c = points['primary'][pos],points['thickness_adjusted'][pos]
                diff = boots['primary'][pos]-boots['thickness_adjusted'][pos]
                attenuation.append({'representation':candidate,'reference':reference,'metric':metric,'primary_advantage':a,'adjusted_advantage':c,
                                    'advantage_reduction':a-c,'ci_low':np.quantile(diff,.025),'ci_high':np.quantile(diff,.975),
                                    'fraction_reduction_descriptive':(a-c)/a if a>0 else np.nan})
    attenuation = pd.DataFrame(attenuation)
    attenuation.to_csv(out/'thickness_advantage_attenuation.csv',index=False)
    curves = pd.concat([pd.read_csv(source/f'inner_alpha_curves_repeat_{r:02d}.csv') for r in range(20)])
    curves.to_csv(out/'inner_alpha_curves.csv',index=False)
    pca = pd.concat([pd.read_csv(source/f'pca_repeat_{r:02d}.csv') for r in range(20)])
    pca.to_csv(out/'pca_variance_all_folds.csv',index=False)
    plot_results(metrics,pca,out)
    write_report(metrics,contrasts,attenuation,out)
    metadata = {'status':'complete; representations remain candidates pending confirmation','config_sha256':config_hash,
                'primary_metric':'delta_r2','holm_family_size':38,'bootstrap_unit':'subject','bootstrap_repetitions':10000,
                'bootstrap_seed':20261202,'repeated_oof_identity_max_error':identity_error,
                'input_sha256':{str(p):digest(p) for p in files},'source_sha256':digest(__file__),
                'report_source_sha256':digest(Path(__file__).with_name('report_depth2080.py')),
                'historical_depth_comparison_sha256':digest(ROOT/'outputs/summary_expanded/representation_metrics.csv'),
                'figure5_context_sha256':{str(p):digest(p) for p in [FEATURE.parent/'summary_lsqr/model_summary.csv',FEATURE.parent/'stability_lsqr/predefined_paired_bootstrap.csv']},
                'git_hash':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},
                'elapsed_seconds':time.time()-started}
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (source/'run_metadata.json').write_text(json.dumps({'status':'complete','repeats':20,'config_sha256':config_hash,
        'per_repeat_metadata':[str(source/f'run_metadata_repeat_{r:02d}.json') for r in range(20)]},indent=2)+'\n')


def plot_results(metrics,pca,out):
    fig,axes = plt.subplots(1,2,figsize=(14,5))
    for analysis,color,offset in [('primary','#226c9d',-.1),('thickness_adjusted','#b45935',.1)]:
        s = metrics[metrics.analysis.eq(analysis)].set_index('representation').loc[NAMES]
        axes[0].errorbar(np.arange(len(NAMES))+offset,s.delta_r2,yerr=[s.delta_r2-s.delta_r2_ci_low,s.delta_r2_ci_high-s.delta_r2],fmt='o',color=color,label=analysis,capsize=2)
        d = pca[pca.analysis.eq(analysis)&pca.inner_fold.eq(-1)][[f'variance_k{k}' for k in range(1,14)]].to_numpy()
        axes[1].plot(np.arange(1,14),d.mean(axis=0),color=color,label=analysis)
        axes[1].fill_between(np.arange(1,14),d.min(axis=0),d.max(axis=0),color=color,alpha=.15)
    axes[0].set_xticks(np.arange(len(NAMES)),NAMES,rotation=60,ha='right')
    axes[0].set_ylabel('OOF delta R² vs covariates; subject-bootstrap 95% CI')
    axes[0].axhline(0,color='gray',lw=.8);axes[0].legend(fontsize=8)
    axes[1].set(xlabel='Retained PCs',ylabel='Training standardized residual variance')
    axes[1].axhline(.95,color='gray',ls='--')
    fig.tight_layout()
    fig.savefig(out/'primary_delta_r2_and_variance.png',dpi=200)
    fig.savefig(out/'primary_delta_r2_and_variance.pdf')
    plt.close(fig)


def write_report(metrics,contrasts,attenuation,out):
    from report_depth2080 import write_report as render
    render(metrics,contrasts,attenuation,out,root=ROOT)


if __name__=='__main__':
    summarize()
