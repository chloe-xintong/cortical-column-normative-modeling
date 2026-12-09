"""Summarize the prespecified rule and draw the four-panel supplement."""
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

REPO=Path(__file__).resolve().parents[3]
OUT=REPO/'analysis_results/equivolume_check'
sys.path.insert(0,str(REPO))
from analysis_results.figure6_new import run_young_reference as base
import nibabel.freesurfer.io as fs


def main():
    geometry=pd.read_csv(OUT/'geometry_displacement_summary.csv')
    agreement=pd.read_csv(OUT/'agreement_metrics.csv')
    age=pd.read_csv(OUT/'depth_contrast_comparison.csv')
    pca=pd.read_csv(OUT/'pca_comparison.csv')
    reprodu=json.loads((OUT/'resampling_reproduction.json').read_text())
    gpass=bool(geometry.p95_mm.max()<1.06)
    ar=agreement.set_index(['comparison','metric']).estimate
    r=float(ar.loc['equivolume_vs_equidistant','median_profile_r'])
    sn=float(ar.loc['equivolume_vs_equidistant','median_snmae_pct'])
    apass=bool(r>=.997 and sn<=1.7)
    age_pass=True
    for model in ['A','B']:
        e=age[(age.scheme=='equivolume')&(age.model==model)&(age.boundary=='original')].iloc[0]
        d=age[(age.scheme=='equidistant')&(age.model==model)&(age.boundary=='original')].iloc[0]
        age_pass &= bool(d.ci_low<=e.estimate<=d.ci_high)
    pc=pca[(pca.scheme=='equivolume')&(pca.component.isin([1,2]))]
    ppass=bool((pc.loading_correlation_with_equidistant>=.99).all())
    checks=dict(geometry_displacement_pass=gpass,agreement_pass=apass,depth_contrast_pass=age_pass,
                pca_loading_pass=ppass,equivalence_claim_allowed=bool(gpass and apass and age_pass and ppass),
                r_shortfall=float(.997-r),snmae_excess_pct_points=float(sn-1.7))
    (OUT/'decision.json').write_text(json.dumps(checks,indent=2)+'\n')
    plot(geometry,agreement,age)
    code_hash=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    meta=dict(status='complete',plan_commit='eb1e050',amendment_commit='d8e5c78',
        source_commit_at_report=code_hash,n_subjects=193,n_nodes=4687,
        input_surface='subject-native FreeSurfer white and pial, barycentrically mapped to fsaverage',
        area_smoothing_fwhm_mm=0,interpolation='scipy.ndimage.map_coordinates order=1',
        bootstrap_draws=10000,bootstrap_seed=20261206,
        timestamp=datetime.now(ZoneInfo('America/New_York')).isoformat())
    (OUT/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    peak=pd.read_csv(OUT/'thickness_peak_comparison.csv')
    lines=['# Equivolume versus equidistant sampling','',
        'Columns and endpoints are unchanged. Each column uses the subject-native pial and white surfaces, mapped to fsaverage-indexed vertices; the surface_tools area formula uses matching subject-native surface areas without smoothing. The original surface_tools function is MIT licensed.','',
        '## Formula and resampling checks','',
        f"Linear-area volume error: {json.loads((OUT/'formula_check.json').read_text())['linear_area_max_volume_fraction_error']:.3g} (<1e-10).",
        f"Equal-depth resampling: {reprodu['n_subjects']} subjects, max absolute MD difference {reprodu['max_absolute_difference']:.3g}, finite-mask mismatches {reprodu['n_finite_mask_mismatch']} (<1e-8 requirement).",'',
        '## Geometry displacement by depth (mm)','',geometry[['depth_index','median_mm','p95_mm','p95_over_fwhm','max_mm']].round(4).to_markdown(index=False),'',
        'DWI voxel sizes are 1 × 1 × 1 mm in all 193 subjects; effective FWHM is 2.12 mm. Maximum depthwise p95 displacement is '+f"{geometry.p95_mm.max():.3f} mm ({geometry.p95_over_fwhm.max():.3f} × FWHM).",'',
        '## Agreement versus O3–O2-Column benchmark','',agreement.round(6).to_markdown(index=False),'',
        '## Key results, paired CN193 ico4 nodes','',age[age.boundary=='original'].round(6).to_markdown(index=False),'',
        pca.round(6).to_markdown(index=False),'',
        'Thickness partial R² peaks:','',peak.round(6).to_markdown(index=False),'',
        '## Prespecified decision','',json.dumps(checks,indent=2),'',
        '**The prespecified equivalence statement is not supported.** The profile correlation falls short of 0.997 by '+f"{checks['r_shortfall']:.4f}"+
        ' and snMAE exceeds 1.7% by '+f"{checks['snmae_excess_pct_points']:.3f}"+' percentage points. Geometry, depth contrasts, and PC1/PC2 loading correlations meet their respective gates.','',
        'PCA and thickness comparisons here apply Figure 3 methods to the same CN193 ico4 nodes for both sampling schemes. They are sampling-scheme sensitivity results, not a rerun of the original full-resolution Figure 3 cohort.','',
        'The referenced `figure_style_requirements.md` was not present in the repository at rendering time; the four requested panels and output formats were produced with the repository\'s existing Matplotlib conventions. Figure styling should be checked against that file if it becomes available.','']
    (OUT/'README.md').write_text('\n'.join(lines))


def plot(geometry,agreement,age):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(9.2,6.8),constrained_layout=True)
    ax=axes[0,0]
    ax.plot(geometry.depth_fraction,geometry.median_mm,color='#216A8A',label='Median')
    ax.plot(geometry.depth_fraction,geometry.p95_mm,color='#C06A33',label='95th percentile')
    ax.axhline(1.06,color='#555555',ls='--',label='FWHM / 2')
    ax.set(xlabel='Depth (0 pial → 1 white)',ylabel='Displacement (mm)',title='a  Geometry displacement')
    ax.legend(frameon=False,fontsize=7)
    nodes=pd.read_csv(base.FIGURE6_ROOT/'ico4_node_metadata.csv').sort_values('node_index')
    curv=np.empty(4687)
    for h in ['lh','rh']:
        mask=nodes.hemisphere.eq(h).to_numpy();v=nodes.loc[mask,'fsaverage_vertex_id'].to_numpy(int)
        curv[mask]=fs.read_morph_data('/home/apps/freesurfer/subjects/fsaverage/surf/'+h+'.curv')[v]
    geom=pd.read_csv(OUT/'geometry_displacement.csv',usecols=['node_index','disp_mm_depth_10'])
    geom=geom.sample(n=min(120000,len(geom)),random_state=20261206)
    ax=axes[0,1];ax.hexbin(curv[geom.node_index.to_numpy(int)],geom.disp_mm_depth_10,
                            gridsize=45,mincnt=1,cmap='Blues',bins='log')
    ax.set(xlabel='Template curvature',ylabel='Mid-depth displacement (mm)',title='b  Curvature and displacement')
    ax=axes[1,0]
    a=agreement.set_index(['comparison','metric']).estimate
    labels=['Profile r','snMAE (%)'];values=[a.loc['equivolume_vs_equidistant','median_profile_r'],a.loc['equivolume_vs_equidistant','median_snmae_pct']]
    refs=[.997,1.7]
    for j,(value,ref) in enumerate(zip(values,refs)):
        ax.text(j,value/ref+.02,f'{value:.3f}' if j==0 else f'{value:.2f}%',ha='center',fontsize=8)
    ax.bar([0,1],np.array(values)/refs,color=['#216A8A','#C06A33'],width=.5)
    ax.axhline(1,color='#555555',ls='--')
    ax.set(xticks=[0,1],xticklabels=labels,ylabel='Ratio to O3–O2-Column benchmark',title='c  Profile agreement')
    ax=axes[1,1]
    subset=age[age.boundary=='original']
    for j,model in enumerate(['A','B']):
        for scheme,offset,color in [('equidistant',-.12,'#216A8A'),('equivolume',.12,'#C06A33')]:
            q=subset[(subset.model==model)&(subset.scheme==scheme)].iloc[0]
            ax.errorbar(j+offset,q.estimate,yerr=[[q.estimate-q.ci_low],[q.ci_high-q.estimate]],
                        fmt='o',color=color,capsize=3,label=scheme if j==0 else None)
    ax.set(xticks=[0,1],xticklabels=['Model A','Model B'],ylabel='Age slope (10⁻³ mm²/s per decade)',title='d  Outer − inner MD contrast')
    ax.legend(frameon=False,fontsize=7)
    for ext in ['pdf','png']:
        fig.savefig(OUT/f'FigS1_equivolume.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
