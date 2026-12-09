"""Build a read-only, source-linked Paper 1 results notebook."""
from pathlib import Path
import re
import nbformat as nbf
from figure_code_cells import STYLE_SRC, PATHS, SECTION_CODE
from fig5_style_cells import STYLE, S24, S25, S32, S33, S25_LOAD

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
N = nbf.v4.new_notebook()
cells = N.cells

def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

sections = [
('1.1','Cohort flow (队列流程)','Fig 2 (QC)','figure2/FULL_COHORT.md','最终'),
('1.2','Method agreement (方法一致性)','Fig 2A–B','figure5/OPTION2_FS_BASELINES.md','最终'),
('1.3','Readout time audit (读出时间)','NEW (PRE-NM task 2)','validation_pre_nm/task2/five_subject_summary.csv','初步'),
('2.1','Distance dependent profile similarity (距离相似性)','Fig 4B','figure4/README.md','初步'),
('2.2','Correlation length and split half reliability (相关长度)','Fig 4C','figure4/README.md','初步'),
('2.3','DK boundary effect (边界效应)','Fig 4D','figure4/README.md','初步'),
('2.4','Sampling density sequence (采样密度)','Fig 5 (rerun)','spatial_scale_unified/outputs/summary/paired_delta_r2_vs_ico4.csv','最终'),
('2.5','Column versus region (柱与区域)','Fig 5 (extended: column vs region)','representation_step1/outputs/summary/representation_metrics.csv','最终'),
('2.S','Alternative spatial representations (补充空间表征)','NEW (SS-E1; supplement)','exploratory_ico4_patch/metrics.csv','初步'),
('3.1','Depth PCA loadings and variance (深度主成分)','Fig 3 (PCA-3 NEW)','representation_step1/outputs/summary/pca_variance_all_folds.csv','初步'),
('3.2','Added depth at column level (柱深度增量)','Fig 5C (NEW)','representation_step1/outputs/summary/representation_metrics.csv','最终'),
('3.3','Spatial and depth increments (空间与深度增量)','NEW','representation_step1/outputs/summary/representation_metrics.csv','初步'),
('4.1','PCA-N model choice (模型选择)','Fig 6A (PCA version NEW)','figure6_modeling/outputs/pca_n/young_loo_mll_differences.csv','最终'),
('4.2','Calibration and stratification (校准)','Fig 6B (strata NEW)','figure6_modeling/outputs/pca_n/older_z_calibration_by_ageband_pc.csv','最终'),
('4.3','M01u comparator (原模型对照)','Fig 6 (original model; supplement)','figure6_modeling/outputs/task4_log_a1/model_mll.csv','初步'),
('5.1','Age band T by PC (年龄分组)','Fig 6C (PCA version)','normative_pcan/aging_T/a1_ageband_point_estimates.csv','初步'),
('5.2','T node maps and reference noise floor (节点图)','Fig 6C','normative_pcan/aging_T/node_maps.csv','待完成'),
('5.3','Z2 age trajectories and 55–75 change (年龄轨迹)','NEW (task A8)','normative_pcan/aging_T/a8_whole_cortex_trajectory_point.csv','初步'),
('5.4','A8 regional inference (区域推断)','NEW (task A8)','normative_pcan/aging_T/a8_region_fdr.csv','待完成'),
('5.5','Depth contrast (深度对比)','NEW (advisor-requested; formerly R9)','depth_density_sensitivity/summary.csv','待完成'),
('5.6','Partial volume simulation (部分容积)','NEW (V2)','csf_pve/outputs/summary/outermost_subject_summary.csv','初步'),
('5.7','Within-region patterns (脑区内模式)','NEW (N2 and A7)','normative_pcan/aging_T/within_region_summary.csv','待完成'),
('5.8','Geometry and CSF strata (几何与 CSF)','NEW (task A9)','normative_pcan/aging_T/a9_summary.csv','待完成'),
('5.9','Cytoarchitecture (细胞构筑)','NEW (task A10; supplement)','normative_pcan/aging_T/a10_summary.csv','待完成'),
('6.1','Cohort counts (队列人数)','Fig 7','normative_pcan/clinical_Z/prerun_cohort_counts.csv','最终'),
('6.2','Primary clinical tests (主要检验)','Fig 7','normative_pcan/clinical_Z/primary_results.csv','最终'),
('6.3','Secondary burden tests (次要检验)','Fig 7','normative_pcan/clinical_Z/secondary_pc2_positive.csv','初步'),
('6.4','Regional MD and thickness comparators (对照)','Fig 7B','normative_pcan/clinical_Z/comparators.csv','待完成'),
('6.5','Individual examples and overlap (个体示例)','Fig 7A','normative_pcan/clinical_Z/fig7a_examples.csv','初步'),
('6.6','Cognitive domains (认知领域)','NEW (exploratory)','normative_pcan/clinical_Z/cognition_domain_results.csv','初步'),
('6.S','Sensitivity analyses (敏感性分析)','Fig 7 (supplement)','normative_pcan/clinical_Z/sensitivity_results_partial.csv','初步'),
('7','Perturbation network IPBN (扰动网络)','NEW','ipbn/summary.csv','待完成'),
]

md('# Paper 1 results summary (结果汇总)\n\nGenerated from existing files only. Statistical estimates, confidence intervals, and p values are read from source outputs. Figures are redrawn from source tables; no analysis is rerun.')
code('''from pathlib import Path
from datetime import datetime, timezone
import subprocess, re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
HERE = Path.cwd()
ROOT = HERE.parents[1]
FIG = HERE / 'figures'; TAB = HERE / 'tables'
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
def commit_of(path):
    p = subprocess.run(['git','log','-1','--format=%h','--',str(path.relative_to(ROOT))],cwd=ROOT,capture_output=True,text=True)
    return p.stdout.strip()
print('Generated:', datetime.now(timezone.utc).isoformat())
print('Repository commit:', subprocess.check_output(['git','rev-parse','--short','HEAD'],cwd=ROOT,text=True).strip())
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','font.size':10})
PC_COLORS = {'PC1':'#3B6FB6','PC2':'#D28A32','PC3':'#5A9B77'}
manifest=[]; migration=[]; issues=[]; statuses=[]
def source(rel):
    p=ROOT/'analysis_results'/rel
    if p.exists(): manifest.append({'source_file':str(p.relative_to(ROOT)),'modified_utc':datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat(),'commit':commit_of(p)})
    else: issues.append('Missing: analysis_results/'+rel)
    return p
def save_plot(fig, stem):
    for ext in ('png','svg'): fig.savefig(FIG/(stem+'.'+ext),dpi=300)
    plt.close(fig)
def load_table(p, name, cols=None):
    if not p.exists(): display(Markdown('**Pending / not found:** `'+str(p.relative_to(ROOT))+'`')); return None
    d=pd.read_csv(p)
    if cols: d=d[[c for c in cols if c in d.columns]]
    d.to_csv(TAB/(name+'.csv'),index=False)
    display(d.head(25))
    return d
def simple_plot(d, stem, title, xcol=None):
    if d is None or len(d)==0: return
    numeric=[c for c in d.select_dtypes(include='number').columns if not re.search('(^n$|count|p_|p_value|se_|sd_|features)',c)]
    if not numeric: return
    y=next((c for c in ['delta_r2_difference','delta_r2','mean_T','estimate_pp','estimate'] if c in numeric),numeric[0])
    x=xcol if xcol in d else next((c for c in ['scale','representation','age_band','test','pc'] if c in d),None)
    fig,ax=plt.subplots(figsize=(7,3.8))
    xx=np.arange(min(len(d),24)); vals=pd.to_numeric(d[y],errors='coerce').iloc[:24]
    ax.bar(xx,vals,color='#3B6FB6',alpha=.85)
    lo=next((c for c in ['ci_low','delta_r2_ci_low'] if c in d),None); hi=next((c for c in ['ci_high','delta_r2_ci_high'] if c in d),None)
    if lo and hi:
        low=pd.to_numeric(d[lo],errors='coerce').iloc[:24]; high=pd.to_numeric(d[hi],errors='coerce').iloc[:24]
        ax.errorbar(xx,vals,yerr=[(vals-low).clip(lower=0),(high-vals).clip(lower=0)],fmt='none',ecolor='#28364A',capsize=3)
    ax.set_xticks(xx, d[x].astype(str).iloc[:24] if x else [str(i) for i in xx],rotation=45,ha='right')
    ax.set_ylabel(y); ax.set_title(title); ax.axhline(0,color='#777',lw=.8)
    save_plot(fig,stem)
    display(Markdown('![Figure](figures/'+stem+'.png)'))
''')
code(STYLE)
md('## Shared plotting style (共享作图风格)\n\nCopied verbatim from `qc/publication_style.py` so it can be adjusted here; only `save_publication_figure` is redefined afterwards to write PNG (300 dpi) and SVG into `figures/`.')
code('# ---- copied from qc/publication_style.py ----\n'+STYLE_SRC.replace('from __future__ import annotations\n','')+'\n\ndef save_publication_figure(fig, stem):\n    finalize_figure(fig)\n    fig.savefig(Path(stem).with_suffix(".png"), dpi=300, bbox_inches="tight")\n    fig.savefig(Path(stem).with_suffix(".svg"), bbox_inches="tight")\n')
code(PATHS)
md('## Open checks (待核对)\n\n- PC2: A1 README specifies positive = outer > inner; old T output reportedly trends more negative with age, while A8 reports +0.217. The orientation discrepancy needs source-level review. No sign is changed here.\n- Readout-time conclusion needs review after the five-subject audit.\n- R7-B commit time reportedly predates task C results; provenance needs review.')
code("source('normative_pcan/aging_T/README.md')")
for sec,title,orig,rel,status in sections:
    p=ROOT/'analysis_results'/rel
    if not p.exists(): status='待完成'
    prereg='analysis_results/normative_pcan/PREREGISTRATION.md' if sec.startswith(('4','5','6')) else 'See source README / preregistration where available'
    stem='S'+sec.replace('.','')+'_'+('NEW' if orig.startswith('NEW') else re.sub(r'[^A-Za-z0-9]','',orig.split('(')[0]))+'_'+re.sub(r'[^a-z0-9]+','_',title.split('(')[0].lower()).strip('_')
    placement='pending decision' if sec.startswith(('6','7')) else ('supplement' if sec.endswith('S') or sec in ('4.3','5.9') else 'main')
    note='\n\n**PC2 orientation:** positive means outer > inner (A1 README); no sign reversal is applied.' if sec.startswith(('3','4','5','6')) else ''
    md(f'### {sec} {title}\n\n| Field | Value |\n|---|---|\n| New section | {sec.split(".")[0]} |\n| Original figure | {orig} |\n| Status | {status} |\n| Source | `analysis_results/{rel}` (commit resolved in manifest) |\n| Preregistration | {prereg} |\n| Figure files | `{stem}.png`, `{stem}.svg` when plotted |'+note)
    code(f"p=source({rel!r})\nstatuses.append(({sec!r},{status!r}))\nmigration.append({{'new_section':{sec!r},'panel_title':{title.split(' (')[0]!r},'original_figure':{orig!r},'new_figure_number':'','placement':{placement!r},'status':{status!r},'figure_file':({stem!r}+'.png' if p.suffix=='.csv' and p.exists() else ''),'source_files':('analysis_results/'+{rel!r} if p.exists() else ''),'commit':commit_of(p) if p.exists() else ''}})\n" + (f"d=load_table(p,{stem!r})\n"+(f"simple_plot(d,{stem!r},{title.split(' (')[0]!r})\n" if orig.startswith('NEW') and sec not in ('1.3','2.S','5.3','5.6','6.6','3.3') and not sec.startswith('4') else '') if p.suffix=='.csv' else "display(Markdown(p.read_text()[:3500] if p.exists() else '**Pending / not found:** `'+str(p.relative_to(ROOT))+'`'))\n"))
    is_new = orig.startswith('NEW')
    if (is_new or sec.startswith('4')) and sec in SECTION_CODE: code(SECTION_CODE[sec])
    if sec=='3.3': code(S25_LOAD+S33)
md('## Status overview and provenance (状态总览与来源)')
code("""overview=pd.DataFrame(statuses,columns=['section','status'])
display(overview.groupby('status').size().rename('sections').to_frame())
pd.DataFrame(manifest).drop_duplicates('source_file').to_csv(HERE/'source_manifest.csv',index=False)
display(Markdown('### Open checks\\n'+'\\n'.join('- '+x for x in issues)))
""")
md('## Figure migration map (图号迁移)')
code("""m=pd.DataFrame(migration)
m.to_csv(HERE/'figure_migration_map.csv',index=False)
display(m)
""")
N.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}}
nbf.write(N,HERE/'paper1_results_summary.ipynb')
