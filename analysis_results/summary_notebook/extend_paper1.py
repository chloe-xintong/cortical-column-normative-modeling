"""One-time notebook layout update; no scientific analysis is run here."""
import json
import base64
from pathlib import Path

p = Path(__file__).with_name('paper1_results_summary.ipynb')
n = json.loads(p.read_text())
marker = '## Revised paper structure: editable figure panels'
n['cells'] = [c for c in n['cells'] if marker not in ''.join(c.get('source', [])) and not c.get('metadata', {}).get('paper1_revised')]

# Place cached previews in the original result sections as well. Previously the
# pictures only appeared in the new appendix at the end of the notebook.
section_previews = {
    '### 1.1': ['S1_Fig2C_registration_qc'],
    '### 1.2': ['Fig1_method_agreement', 'S1_Fig2A_vertex_agreement', 'S1_Fig2B_curvature'],
    '### 1.3': ['S13_NEW-PRE-NM-task2_D0165_band_changes'],
    '### 2.1': ['S2_Fig4B_real_vs_null'],
    '### 2.2': ['S2_Fig4C_correlation_length'],
    '### 2.3': ['S2_Fig4D_boundary'],
    '### 3.1': ['Fig3_PCAN_loadings_variance'],
    '### 4.1': ['S41_Fig6A-PCA_delta_mll'],
    '### 4.2': ['S42_Fig6B-strata_calibration'],
    '### 5.3': ['Fig5_Z2_age_trajectories'],
    '### 5.5': ['S5_NEW_depth_contrast_reference'],
}
expanded = []
for cell in n['cells']:
    expanded.append(cell)
    heading = ''.join(cell.get('source', []))
    stems = next((v for k, v in section_previews.items() if heading.startswith(k)), [])
    if stems:
        code = 'from IPython.display import Image, display\nfrom pathlib import Path\n'
        code += 'for name in ' + repr(stems) + ':\n'
        code += "    display(Image(filename=str(Path('figures') / (name + '.png'))))\n"
        outputs = []
        for stem in stems:
            image = p.with_name('figures') / (stem + '.png')
            if image.exists():
                outputs.append({'output_type':'display_data',
                                'data':{'image/png':base64.b64encode(image.read_bytes()).decode('ascii'),
                                        'text/plain':[stem + '.png']},'metadata':{}})
        expanded.append({'cell_type':'code','metadata':{'paper1_revised':True},
                         'source':code.splitlines(True),'execution_count':None,'outputs':outputs})
n['cells'] = expanded

def add(kind, src):
    n['cells'].append({'cell_type':kind,'metadata':{'paper1_revised':True},'source':src.splitlines(True), **({'execution_count':None,'outputs':[]} if kind=='code' else {})})

add('markdown', marker + '''

This is the current figure order. Each cell below reads an existing output. Change plotting parameters in place and rerun that cell. The earlier numbered sections remain as an analysis ledger; this section controls the manuscript figure list. Original figures are copied into `figures/` and displayed here. `待完成` means the required output was not found or cannot be identified unambiguously; it is not a claim that an analysis was run.
''')
add('code', '''from pathlib import Path
import shutil
from paper1_plot_style import configure, figure, panel_labels, export, JOURNAL
configure(JOURNAL)
from IPython.display import Image, display
import subprocess, json
PAPER_FIG = HERE / 'figures'
PAPER_FIG.mkdir(exist_ok=True)
F2M = Path('/mnt/newStor/paros/paros_WORK/xintong/results/qc/template_registration_comparison/figure2_method_comparison_fsaverage')
F4O = Path('/mnt/newStor/paros/paros_WORK/xintong/result/cortical_trajectory_analysis/analysis_results/figure4/outputs/coverage95_pass_313')
def original_panel(panel, src):
    src = Path(src)
    if not src.exists():
        print(panel, '待完成: source missing:', src)
        return
    dst = PAPER_FIG / (panel + src.suffix)
    shutil.copy2(src, dst)
    display(Image(filename=str(dst)))
    print(panel, '复制:', src)
def record_data(panel, *paths):
    records = []
    for path in map(Path, paths):
        dst = PAPER_FIG / (panel + '_' + path.stem + path.suffix)
        shutil.copy2(path, dst)
        try: rel = path.relative_to(ROOT)
        except ValueError: rel = path
        commit = subprocess.run(['git','log','-1','--format=%h','--',str(rel)], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        records.append({'source':str(path), 'copy':str(dst), 'commit':commit or 'external/untracked'})
    (PAPER_FIG / (panel + '_sources.json')).write_text(json.dumps(records, indent=2))

def editable_panel(panel, fig):
    fig.tight_layout()
    export(fig, panel, PAPER_FIG)
    display(fig)
    plt.close(fig)
''')
add('markdown','### 1 测量与质控 · 正文及补充\n')
add('code', '''# 1B, 1S-1, 1S-2: original figures
original_panel('S1_Fig2C_registration_qc', F2M/'figures/Figure2C_T1_DWI_registration_cost.png')
original_panel('S1_Fig2A_vertex_agreement', F2M/'figures/Figure2A_O2Column_vs_O3_inflated.png')
original_panel('S1_Fig2B_curvature', F2M/'figures/Figure2B_profile_MAE_vs_curvature.png')
# 1C: editable plot from the original subject summary; r and normalized MAE keep separate axes.
d = pd.read_csv(F2M/'figure2A_subject_level_profile_agreement.csv')
fig, ax = figure('double', 70, ncols=2)
for a, metric in zip(ax, ['Profile correlation','sNMAE (%)']):
    q = d[d.metric.eq(metric)]
    groups = [g.subject_median.dropna().to_numpy() for _,g in q.groupby('comparison_label',sort=True)]
    if groups:
        a.violinplot(groups, showmedians=True)
        a.set_xticks(range(1,len(groups)+1), sorted(q.comparison_label.unique()), rotation=20)
    a.set_ylabel('Subject median ' + (r'$r$' if metric == 'Profile correlation' else 'sNMAE (%)'))
record_data('Fig1_method_agreement', F2M/'figure2A_subject_level_profile_agreement.csv')
panel_labels(ax); editable_panel('Fig1_method_agreement', fig)
''')
add('code', '''# 1S-4: geometry age effects; saved node-level regression, no refit.
q = pd.read_csv(ROOT/'analysis_results/curvature_age_check/outputs/node_age_regression.csv')
fig, ax = figure('single', 65)
for name,g in q.groupby('measure'):
    ax.hist(g.slope_decade_over_sd.dropna(), bins=50, histtype='step', density=True, label=name)
ax.axvline(0,color='0.4',lw=.5,ls='--'); ax.set(xlabel='Age slope per decade / node SD',ylabel='Density')
ax.legend(); record_data('FigS1_geometry_age', ROOT/'analysis_results/curvature_age_check/outputs/node_age_regression.csv')
editable_panel('FigS1_geometry_age',fig)
''')
add('markdown','### 2 信息量：空间线\n')
add('code', '''# 2A, 2C, 2D: original panels, preserved as preliminary/final according to the checklist.
original_panel('S2_Fig4B_real_vs_null', F4O/'acquisition_null_fwhm0_seedfix/cohort/Figure4B_ico5_K15_formal_main.png')
original_panel('S2_Fig4C_correlation_length', F4O/'correlation_length/cohort/Figure4C_ico5_K15_correlation_length.png')
original_panel('S2_Fig4D_boundary', F4O/'boundary_matched/formal/cohort/Figure4D_boundary_matched_0_10.png')
''')
add('markdown','### 3 信息量：深度线\n')
add('code', '''# 3B: PCA-N young basis and variance, editable from saved outputs.
b = pd.read_csv(ROOT/'analysis_results/figure6_modeling/outputs/pca_n/basis_loadings.csv')
v = pd.read_csv(ROOT/'analysis_results/figure6_modeling/outputs/pca_n/variance_explained.csv')
fig, ax = figure('double', 70, ncols=2)
for i,pc in enumerate(['PC1','PC2','PC3']):
    ax[0].plot(b.depth_index/20,b[pc],label=pc,color=PC_COLORS[pc])
ax[0].axhline(0,color='0.6',lw=.5,ls='--'); ax[0].set(xlabel='Relative depth (0 = pial, 1 = white)',ylabel='Loading');ax[0].legend()
ax[1].bar(v.component[:3],v.variance_fraction[:3],color=[PC_COLORS[f'PC{i}'] for i in range(1,4)])
ax[1].set(xlabel='PC',ylabel='Variance fraction',xticks=[1,2,3])
record_data('Fig3_PCAN_loadings_variance', ROOT/'analysis_results/figure6_modeling/outputs/pca_n/basis_loadings.csv', ROOT/'analysis_results/figure6_modeling/outputs/pca_n/variance_explained.csv')
panel_labels(ax); editable_panel('Fig3_PCAN_loadings_variance',fig)
''')
add('markdown','### 4 规范建模\n\nThe existing 4.1–4.3 cells above contain editable PCA-N model selection and calibration plots. The remaining panels are tracked in the inventory below.\n')
add('markdown','### 5 衰老\n')
add('code', '''# 5E: existing depth-density figure, shown for reference.\n# 5B: saved Z2 trajectory estimates; panel is editable.
original_panel('S5_NEW_depth_contrast_reference', ROOT/'analysis_results/depth_density_sensitivity/supplementary_depth_density_sensitivity.png')
whole = pd.read_csv(ROOT/'analysis_results/normative_pcan/aging_T/a8_whole_cortex_trajectory_point.csv')
depth = pd.read_csv(ROOT/'analysis_results/normative_pcan/aging_T/a8_depth_trajectory_point.csv')
fig, ax = figure('double', 70, ncols=2)
for pc in ['PC1','PC2','PC3']:
    ax[0].plot(whole.age,whole[pc],label=pc,color=PC_COLORS[pc])
for band in ['outer','middle','inner']:
    ax[1].plot(depth.age,depth[band],label=band)
for a in ax: a.set_xlabel('Age (years)');a.legend()
ax[0].set_ylabel('Mean PC score');ax[1].set_ylabel('Reconstructed mean MD')
record_data('Fig5_Z2_age_trajectories', ROOT/'analysis_results/normative_pcan/aging_T/a8_whole_cortex_trajectory_point.csv', ROOT/'analysis_results/normative_pcan/aging_T/a8_depth_trajectory_point.csv')
panel_labels(ax); editable_panel('Fig5_Z2_age_trajectories',fig)
''')
add('markdown','### 6 个体偏离与临床、认知\n\nExisting 6.1–6.S cells above contain the saved clinical tables. PCA-N maps need a verified node-to-surface mapping before drawing.\n\n### 7 扰动网络\n\n待完成：尚未运行。\n')
add('code', '''# Figure inventory: source and availability are checked at notebook execution time.
panel_rows = [
('1A','最终','正文','复制/新画','柱构建示意图',None),('1B','最终','正文','复制','配准质控与队列流程',F2M/'figures/Figure2C_T1_DWI_registration_cost.png'),
('1C','最终','正文','重画','方法一致性',F2M/'figure2A_subject_level_profile_agreement.csv'),('1S-1','最终','补充','复制','顶点一致性',F2M/'figures/Figure2A_O2Column_vs_O3_inflated.png'),('1S-2','最终','补充','复制','曲率关系',F2M/'figures/Figure2B_profile_MAE_vs_curvature.png'),('1S-3','初步','补充','新增','读出时间',ROOT/'analysis_results/validation_pre_nm/task2/all_subject_depth_metrics.csv'),('1S-4','最终','补充','新增','几何年龄效应',ROOT/'analysis_results/curvature_age_check/outputs/node_age_regression.csv'),
('2A','初步','正文','复制','真实数据与零模型',F4O/'acquisition_null_fwhm0_seedfix/cohort/Figure4B_ico5_K15_formal_main.png'),('2B','待完成','正文','新增','FWHM 敏感性',ROOT/'results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15/acquisition_null_matched_fwhm/cohort'),('2C','最终（解释待定）','正文','复制','相关长度',F4O/'correlation_length/cohort/Figure4C_ico5_K15_correlation_length.png'),('2D','最终','正文','复制','DK 边界',F4O/'boundary_matched/formal/cohort/Figure4D_boundary_matched_0_10.png'),('2E','初步','正文','重画','采样密度',ROOT/'analysis_results/spatial_scale_unified/outputs/summary/paired_delta_r2_vs_ico4.csv'),('2S-1','最终','补充','新增','有效平滑度',ROOT/'analysis_results/figure4/audits/psf_basis/afni_fwhm_summary.csv'),('2S-2','最终','补充','新增','区域与 patch',ROOT/'analysis_results/exploratory_ico4_patch/metrics.csv'),
('3A','待完成','正文','重画','厚度三分位剖面',None),('3B','待完成','正文','重画','PCA 载荷与方差',ROOT/'analysis_results/figure6_modeling/outputs/pca_n/basis_loadings.csv'),('3C','待完成','正文','新增','PC score map',None),('3D','初步','正文','新增','空间与深度增量',ROOT/'analysis_results/representation_step1/outputs/summary/representation_metrics.csv'),('3S-1','待完成','补充','重画','示例区域剖面',None),('3S-2','最终','补充','复制','得分厚度与保留曲线',None),('3S-3','初步','补充表','新增','全部增量表',ROOT/'analysis_results/representation_step1/outputs/summary/representation_metrics.csv'),
('4A','最终','正文','新增','模型选择',ROOT/'analysis_results/figure6_modeling/outputs/pca_n/young_loo_mll_differences.csv'),('4B','最终','正文','新增','年轻组校准',ROOT/'analysis_results/figure6_modeling/outputs/pca_n/young_loo_calibration_by_pc.csv'),('4C','最终','正文','新增','Z2 分层校准',ROOT/'analysis_results/figure6_modeling/outputs/pca_n/older_z_calibration_by_ageband_pc.csv'),('4D','待完成','正文','新增','规范年龄曲线',None),('4S-1','最终','补充表','新增','模型选择对照',ROOT/'analysis_results/figure6_modeling/outputs/pca_n/young_loo_mll_differences.csv'),('4S-2','最终','补充','新增','投影残差',ROOT/'analysis_results/figure6_modeling/outputs/pca_n/projection_residual_distribution.csv'),
('5A','初步','正文','新增','年龄段 T',ROOT/'analysis_results/normative_pcan/aging_T/a1_ageband_point_estimates.csv'),('5B','初步','正文','新增','Z2 轨迹',ROOT/'analysis_results/normative_pcan/aging_T/a8_whole_cortex_trajectory_point.csv'),('5C','待完成','正文','新增','55–75 Δ 地图',ROOT/'analysis_results/normative_pcan/aging_T/a8_node_delta_point.csv'),('5D','待完成','正文','新增','DK 区域推断',None),('5E','最终','正文','新增','深度对比',ROOT/'analysis_results/depth_density_sensitivity/supplementary_depth_density_sensitivity.png'),('5F','待完成','正文','新增','部分容积模拟',None),('5G','待完成','正文','新增','衰老机制分层',None),('5S-1','待完成','补充','新增','T 地图与噪声底',None),('5S-2','待完成','补充或正文','新增','脑区内模式',None),('5S-3','待完成','补充','新增','细胞构筑',None),
('6A','初步','待定','新增','偏离负荷分布',ROOT/'analysis_results/normative_pcan/clinical_Z/participant_table.csv'),('6B','初步','待定','新增','主要检验',ROOT/'analysis_results/normative_pcan/clinical_Z/primary_results.csv'),('6C','待完成','待定','新增','MD/厚度对照',None),('6D','待完成','待定','重画','个体示例与重叠',ROOT/'analysis_results/normative_pcan/clinical_Z/fig7a_examples.csv'),('6S','初步','补充','新增','认知领域',ROOT/'analysis_results/normative_pcan/clinical_Z/cognition_domain_results.csv'),('7','待完成','占位','新增','扰动网络',None)]
inventory = pd.DataFrame(panel_rows,columns=['panel','status','placement','method','content','source'])
inventory['source_exists'] = inventory.source.map(lambda p: bool(p is not None and Path(p).exists()))
display(inventory)
inventory.to_csv(HERE/'paper1_revised_figure_inventory.csv',index=False)
legacy = ['旧 Fig 5 MAE','旧 Fig 7 Warped BLR / fixed fold','原 Fig 6C M01u T map','原 Fig 3B two-PC version']
display(pd.DataFrame({'legacy_excluded':legacy}))
''')
# Store previews in code-cell outputs so they appear as soon as the notebook opens.
# Rerunning a plotting cell replaces its cached output with the edited figure.
previews = {
    '# 1B, 1S-1': ['S1_Fig2C_registration_qc', 'S1_Fig2A_vertex_agreement',
                    'S1_Fig2B_curvature', 'Fig1_method_agreement'],
    '# 1S-4': ['FigS1_geometry_age'],
    '# 2A, 2C': ['S2_Fig4B_real_vs_null', 'S2_Fig4C_correlation_length', 'S2_Fig4D_boundary'],
    '# 3B:': ['Fig3_PCAN_loadings_variance'],
    '# 5E:': ['S5_NEW_depth_contrast_reference', 'Fig5_Z2_age_trajectories'],
}
for cell in n['cells']:
    if cell['cell_type'] != 'code' or not cell.get('metadata', {}).get('paper1_revised'):
        continue
    source = ''.join(cell['source'])
    stems = next((v for k, v in previews.items() if source.startswith(k)), [])
    cell['outputs'] = []
    for stem in stems:
        image = p.with_name('figures') / (stem + '.png')
        if image.exists():
            cell['outputs'].append({
                'output_type': 'display_data',
                'data': {'image/png': base64.b64encode(image.read_bytes()).decode('ascii'),
                         'text/plain': [stem + '.png']},
                'metadata': {},
            })
p.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n')
