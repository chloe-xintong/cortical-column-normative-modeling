"""Reorder paper1_results_summary.ipynb into the method-paper structure (plan of 2026-12-06).

Only reorders cells, adds headings, status tables, captions and placeholders, and embeds existing figure files.
Nothing is recomputed; existing code cells are kept verbatim. Old panels not used by the plan go to an
"unplaced" section. A shared-definitions cell (copied from 2E/2F) keeps top-to-bottom execution valid after
reordering (Fig 3c now precedes S3-2).

The builder (build_paper1_notebook.py) still produces the old order; do not rerun it over this notebook.
Run once from summary_notebook/: python restructure_paper_structure.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE / 'paper1_results_summary.ipynb'

# new id, title, doc entry, old id (or None = new), status, note, kind, payload
# kind: 'old' (payload = list of old cell indices), 'ref' (payload = new id that already shows it),
#       'img' (payload = list of (relative path, alt)), 'todo' (payload = what is missing)
PLAN = [
    ('Fig 1', 'Measurement, method comparison and quality control (Results §1)', None),
    ('1a', 'Column sampling schematic', 'Column sampling pipeline; Column definition', '1A', '待做', 'Needs a separate vector drawing', 'old', [3, 4]),
    ('1b', 'Cohort flow 325 → 320 → 313 → 194 CN → 193', 'Cohort', '1B', '需修改', 'Add the last step: 1 participant with missing sex excluded → 193', 'old', [5, 6]),
    ('1c', 'Method agreement: participant-level profile r and snMAE', 'Method agreement', '1C (original Fig 2A–B)', '需修改', 'Caption: define snMAE; 320 → 293 reflects data availability', 'old', [7, 8]),
    ('1d', 'Sampling geometry: pial-end endpoint error by curvature (gyral / sulcal), O3 vs O2-FS', 'Sampling geometry vs normal projection', '新增 (FigS_sampling_geometry panel a)', '完成', 'Take panel a out of the four-panel figure for the main text', 'img',
     [('../sampling_geometry_check/FigS_sampling_geometry.png', 'FigS_sampling_geometry (panel a = 1d)')]),
    ('1e', 'Conclusions do not depend on the sampling method: O3 vs O2-FS age ΔR², depth-contrast slopes (models A, B), paired', 'Method agreement (new part)', '新增', '待做', 'Data exist (`sampling_geometry_check/RESULTS.md`); only the plot is missing', 'todo',
     'Plot from `sampling_geometry_check/age_prediction_o2fs_vs_o3_comparison.csv` and `depth_contrast_o2fs_vs_o3.csv`; not drawn yet.'),
    ('S1-1', 'Insula example: normal projection vs column path (coronal, oblique)', 'Sampling geometry', '新增 (FigS_insula_projection_example)', '完成', '', 'img',
     [('../sampling_geometry_check/FigS_insula_projection_example.png', 'FigS_insula_projection_example')]),
    ('S1-2', 'Sampling-geometry four-panel figure (endpoints, ribbon containment, blurred purity, noise correlation)', 'Sampling geometry', '新增 (FigS_sampling_geometry)', '完成', 'Same file as 1d; caption in `sampling_geometry_check/FigS_sampling_geometry.caption.txt`', 'ref', '1d'),
    ('S1-3', 'O2-FS difference by curvature bin', 'Method agreement', '1S-2', '需修改', 'x axis: state that it is |curv|', 'old', [11, 12]),
    ('S1-4', 'Equivolume vs equidistant (displacement, displacement vs curvature, profile agreement, depth contrast)', 'Equivolume vs equidistant', '新增 (FigS1_equivolume)', '需修改', 'Panel c: raw values next to the benchmark, not a ratio; panel b: add binned median line', 'img',
     [('../equivolume_check/FigS1_equivolume.png', 'FigS1_equivolume')]),
    ('S1-5', 'Readout-time spot check (difference / SD, between-node r, by depth)', 'New finding (acquisition parameters)', '1S-3', '需修改', 'Panel b: add the prespecified threshold line; write the y-axis labels in full', 'old', [13, 14]),
    ('S1-6', 'b0 mask check (overlays, 6 participants)', 'b0 brain mask', '新增 (v2_simulation/mask_qc)', '完成', 'Choose 2–3 representative overlays', 'img',
     [(f'../figure6_modeling/outputs/v2_simulation/mask_qc/{s}_b0_mask_overlay.png', s) for s in ('D0100', 'D0228', 'D0417')]),

    ('Fig 2', 'Cortical geometry and resolution (Results §2)', None),
    ('2a', 'Distribution of node-level |r| with age: thickness, curvature, sulc; dashed null expectation', 'Thickness and age; Curvature and sulcal depth', '1S-4 (related: node-level slopes)', '待做', 'Data in `curvature_age_check/`; current 1S-4 shows slopes, not |r|', 'old', [15, 16]),
    ('2b', 'Partial R² of thickness for MD by depth (equidistant solid, equivolume dashed)', 'Thickness and MD', '新增 (original Fig 3C; not in this notebook)', '需修改', 'Add the equivolume curve; harmonise the peak value', 'todo',
     'Original Fig 3C partial-R² panel is not in this notebook; equivolume curve to be added.'),
    ('2c', '"Ends − middle" and "gradient" vs thickness (hexbin)', 'Thickness and MD', '3S-2 (F2d)', '需修改', 'Use the original Fig 3 spatial PCA (after the C2 rerun); hexbin', 'old', [47, 48]),
    ('2d', 'Before vs after thickness adjustment: spatial r and node SD', 'Implications', '3S-1a', '需修改', 'Remove the mean-profile panel (a)', 'old', [43, 44]),
    ('S2-1', 'Brain map of thickness–age r (FDR-significant nodes only)', 'Thickness and age', '新增', '待做', '', 'todo', 'Not drawn.'),
    ('S2-2', 'Effective FWHM in 30 participants (tensor residual 2.12 mm, b0 difference 1.69 mm; nominal 1 mm line)', 'Resolution', '2S-1', '需修改', 'Check the two estimates and the 1 mm reference line', 'old', [30, 31]),

    ('Fig 3', 'Information content: depth (Results §3–4; spatial part as method note)', None),
    ('3a', 'Original Fig 3 spatial PCA loadings by depth (gradient, ends − middle; overall level dashed)', 'Profile structure', '新增 (original Fig 3 loadings; not in this notebook)', '需修改', 'Spatial PCA, not PCA-N; flip the gradient so that outer-high is positive', 'todo',
     'Original Fig 3 spatial-PCA loading panel is not in this notebook.'),
    ('3b', 'Spatial PCA score maps (gradient, ends − middle, centred overall level)', 'Profile structure', '新增 (original Fig 3 score maps; not in this notebook)', '需修改', 'May move to the supplement; caption to state the correspondence', 'todo',
     'Original Fig 3 spatial-PCA score maps are not in this notebook.'),
    ('3c', 'Depth representations: column mean, profile moments, PCA-3, 6 points, 21 points (primary, thickness adjusted); three brackets', 'Depth-dimension series; Gain from depth', '3D', '需修改', 'Profile moments not yet run; brackets: column mean vs 21, PCA-3 vs 21 (preregistered non-inferiority), PCA-3 vs moments', 'old', [41, 42]),
    ('S3-1', 'Sampling-density curve (ico3, ico4, ico5, fsaverage; parcellation as reference), no values on points', 'Sampling density', '2E (original Fig 5B / ico v2)', '需修改', '193-participant version; remove values on points', 'old', [26, 27]),
    ('S3-2', '2 × 2: region / column × mean / profile', 'Column vs region', '2F (table under it)', '需修改', 'Turn the table into a figure', 'old', [28, 29]),
    ('S3-3', 'Patch and Schaefer comparison', 'Schaefer and patch', '2S-2', '完成', '', 'old', [32, 33]),
    ('S3-4', 'Local similarity and matched-FWHM null', 'Spatial organization', '2A, 2B (original Fig 4)', '需修改', 'Replace with the 2.12 mm matched version', 'old', [18, 19, 20, 21]),
    ('S3-5', 'Full depth series (PCA-1/2 light grey, 3 points, interior depths 20–80%)', 'Depth-dimension series', '新增 (FigS4_depth_series)', '待做', '3 points, interior depths and profile moments not run; current file shown', 'img',
     [('../depth_series/FigS4_depth_series.png', 'FigS4_depth_series (current version)')]),
    ('S3-6', 'α-grid sensitivity', 'Depth-dimension series', '新增', '待做', '', 'todo', 'Not run.'),
    ('S3-7', 'Thickness-adjusted parcel profiles (thickness P10/50/90 regions)', 'Profile structure', '3A, 3S-1b', '待做', 'Task 4 results not saved', 'old', [35, 36, 45, 46]),

    ('Fig 4', 'Normative model (Results §5)', None),
    ('4a', 'PCA-N loadings by depth (PC1 70.4%, PC2 20.0%, PC3 6.6%); shading for the two contrast bands and the partial-volume zone (~0–10%)', 'Model', '5A-0', '需修改', 'Partial-volume zone in a light colour distinct from the two bands; caption to give the source', 'old', [67, 68]),
    ('4b', 'Histogram of young leave-one-out T (three PCs)', 'Calibration', '4B (related: young calibration)', '待做', 'Current 4B is a calibration summary, not the histogram', 'old', [56, 57]),
    ('4c', 'Z2 stratified coverage (age band × PC), 93.5–97.0% band shaded, 95.45% reference', 'Calibration', '4C', '需修改', 'Legend with meaningful names; caption to give tail proportions', 'old', [58, 59]),
    ('4d', 'Normative curves: PC1 for thickness P10/50/90 regions (median + 5–95%, 25–75% bands + CN scatter)', 'Model validation', '4D', '待做', 'Region-selection rule goes in the caption', 'old', [60, 61]),
    ('S4-1', 'QQ plots (one panel per PC, ~200 quantiles)', 'Calibration', '新增', '待做', '', 'todo', 'Not drawn.'),
    ('S4-2', 'Stratified coverage table', 'Calibration', '新增 (data as 4C)', '待做', '', 'todo', 'Table from `older_z_calibration_by_ageband_pc.csv` not yet laid out.'),
    ('S4-3', 'Node SD map (C4)', 'Calibration', '新增', '待做', '', 'todo', 'Not drawn.'),
    ('S4-4', 'Candidate models (pooled / unpooled, t / normal; ΔMLL and coverage; bandwidth record)', 'Model', '4A', '需修改', 'Add coverage and the bandwidth record', 'old', [54, 55]),
    ('S4-5', 'M01u comparison', 'Model', '4S-1', '完成', '', 'old', [62, 63]),

    ('Fig 5', 'Ageing as an application (Results §6)', None),
    ('5a', 'PC1 Δ(55→75) DK map (sequential scale, significant regions outlined)', 'Spatial distribution', '5D', '需修改', 'Main text: PC1 only, left lateral and medial; A8 outlier review done (amendment 3: FDR counts unchanged)', 'old', [75, 76]),
    ('5b', 'Age slope of the depth contrast: observed vs partial-volume simulation (models A, B × original, shifted bands)', 'Independent confirmation: depth contrast; Partial volume', '5F a', '需修改', 'x axis: meaningful labels', 'old', [80, 81]),
    ('5c', 'Age slope by depth: observed vs simulated (21 depths + CI), shading for the two bands and the partial-volume zone', 'Partial volume', '5F c', '需修改', 'Confirm no extra smoothing', 'ref', '5b'),
    ('5d', 'Mechanism: ageing effect by sulc and CSF-increase quintile (PC1, depth contrast A, B)', 'Aging mechanisms', '5G', '需修改', 'x axis: direction labels; legend out of the data area; CSF panel to be redone with the surface method', 'old', [82, 83]),
    ('5e', '(Optional) Age scale: region × age rate heatmap, or literature-region trajectories', '(to be added to the document)', '新增 (FigS_age_scale_*)', '需修改', 'Analysis now complete (`AGE_SCALE_2026-12-06.md`); peak age uninformative under df = 2', 'img',
     [('../normative_pcan/aging_T/FigS_age_scale_heatmap_lobe.png', 'FigS_age_scale_heatmap_lobe'),
      ('../normative_pcan/aging_T/FigS_age_scale_trajectories.png', 'FigS_age_scale_trajectories')]),
    ('S5-1', 'Node Δ maps (PC1–3, diverging scale)', 'Spatial distribution', '5C', '完成', 'Negative-CI outlines added (pieces ≥ 3 nodes)', 'old', [73, 74]),
    ('S5-2', 'DK maps (PC1–3, both hemispheres)', 'Spatial distribution', '5D full version', '完成', 'Drawn by the 5a cell (`S5D_NEW_dk68_fdr_maps_full`)', 'ref', '5a'),
    ('S5-3', 'DK forest plot + `TableS_A8_DK68`', 'Spatial distribution; Aging mechanisms', 'FigS_A8_DK_forest (5D supplement)', '需修改', 'Partial-volume column: negative and no-data markers, legend, x label', 'old', [77]),
    ('S5-4', 'Simulated / observed ratio in common units (PC1–3), post hoc', 'Depth direction', '5F b', '需修改', 'Add CI to the percentages', 'ref', '5b'),
    ('S5-5', 'All 13 V2 sensitivity conditions; post hoc e, f, g', 'Partial volume', 'V2 result table', '完成', 'To be laid out as a table', 'todo', 'Sources: `figure6_modeling/outputs/v2_simulation/` and `V2_POSTHOC_2026-12-06.md`; table not yet laid out in this notebook.'),
    ('S5-6', 'Comparison with the sensorimotor–association axis and thickness Δ', 'Aging mechanisms', 'FigS_5D_SA_axis', '完成', '', 'img',
     [('../normative_pcan/aging_T/FigS_5D_SA_axis.png', 'FigS_5D_SA_axis')]),
    ('S5-7', 'A9 full correlation table (spin p)', 'Aging mechanisms', 'A9 table (5G cell)', '完成', 'Displayed by the 5d cell', 'ref', '5d'),
    ('S5-8', 'Surface-based CSF: vs FAST, by sulc bin, redone quintile figure', 'Partial volume; Aging mechanisms', '新增', '待做', 'B3, B6 running', 'todo', 'Waiting for B3/B6.'),
    ('S5-9', 'Cytoarchitecture (von Economo, Mesulam, BigBrain layer IV): baseline and ageing', 'Aging mechanisms', '5S-3', '待做', 'A10 step 1', 'old', [88, 89]),
    ('S5-10', 'Within-region pattern (N2)', 'Within-region pattern', '5S-2', '待做', '', 'old', [86, 87]),
    ('S5-11', 'A8 with the interior depth basis (h)', 'Depth direction', '新增', '待做', '', 'todo', 'Not drawn.'),

    ('Fig 6', 'Individual deviation, clinical groups and cognition (Results §7, short)', None),
    ('6a', 'Deviation burden: CN, MCI, AD', 'Group comparisons', '6A', '需修改', 'May move to the supplement (undecided)', 'old', [91, 92]),
    ('6b', 'Deviation burden and global cognition', 'Cognition', '6B', '需修改', 'May move to the supplement (undecided)', 'old', [93, 94]),
    ('S6-1', 'Cognitive domains (exploratory)', 'Cognition', '6S', '需修改', '', 'old', [99, 100]),
    ('S6-2', 'Comparison with regional MD and thickness deviations', 'Group comparisons', '6C', '待做', '', 'old', [95, 96]),
    ('S6-3', 'Minimum detectable effect', 'Group comparisons', '新增', '待做', '', 'todo', 'Not run.'),

    ('§8', 'Network (to be decided with the supervisor: IPBN module network or MPC)', None),
    ('8', 'Placeholder', 'Network', '7', '待做', '', 'old', [101, 102]),
]
UNPLACED = [('1S-1', [9, 10]), ('2C', [22, 23]), ('2D', [24, 25]), ('3B', [37, 38]), ('3C', [39, 40]),
            ('3S-3', [49, 50]), ('第 3 节结果摘要', [51, 52]), ('4S-2', [64, 65]), ('5A', [69, 70]), ('5B', [71, 72]),
            ('5E', [78, 79]), ('5S-1', [84, 85]), ('6D', [97, 98])]


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)}


def demote(cell, old_id):
    s = ''.join(cell['source'])
    s = re.sub(r'^(#{2,4}) ', lambda m: '#' * min(len(m.group(1)) + 1, 6) + ' ', s, count=1, flags=re.M)
    s = s.replace('\n', f'\n\n*（旧编号 {old_id} 的原说明，保留）*\n', 1) if s.startswith('#') else s
    c = dict(cell); c['source'] = s.splitlines(keepends=True)
    return c


def main():
    nb = json.loads(NB.read_text())
    cells = nb['cells']
    assert ''.join(cells[41]['source']).startswith('### 3D') and ''.join(cells[102]['source']).startswith("pending('7'"), \
        'Notebook is not in the old structure; already restructured?'
    used = set()
    rows = [r for r in PLAN if len(r) > 3]
    # header: mapping and status summary
    head = ['## 新结构：旧编号 → 新编号（2026-12-06）', '',
            '按方法学论文结构重排（Paper Structure and Results 文档）；只重排、改标签、补图注，未重新计算。'
            '状态：**完成** 可直接用；**需修改** 已有、待改（见备注）；**待做** 结果或图未有。'
            '“新增”= 当前 notebook 无对应面板。', '',
            '| 新编号 | 内容 | 旧编号 | 状态 |', '|---|---|---|---|']
    for r in rows:
        head.append(f'| {r[0]} | {r[1]} | {r[3]} | {r[4]} |')
    head += ['', '**未纳入新结构的旧面板**（放在文末“未纳入”节，未删除）：' + '、'.join(u for u, _ in UNPLACED) + '。']
    counts = {k: sum(r[4] == k for r in rows) for k in ('完成', '需修改', '待做')}
    head += ['', f"**状态汇总：** 完成 {counts['完成']}，需修改 {counts['需修改']}，待做 {counts['待做']}（共 {len(rows)} 个面板）。",
             '', '图注语言为英文，面板字母小写粗体；PCA-N：PC1 = 整体水平（偏重外层），PC2 = 外层 − 内层（外层高为正），'
             'PC3 = 两端 − 中间。第 3 张图的空间 PCA 按含义命名（梯度、两端 − 中间、整体水平）。',
             '', '*注：`build_paper1_notebook.py` 仍按旧结构生成，不要用它覆盖本 notebook；重排脚本为 `restructure_paper_structure.py`。*']
    title = cells[0]
    shared = {'cell_type': 'code', 'metadata': {}, 'outputs': [], 'execution_count': None, 'source': (
        "# Shared definitions (copied verbatim from the 2E and 2F cells) so that Fig 3c can run before S3-2 after reordering.\n"
        + ''.join(cells[27]['source']).split('ORDER = ')[0].split('\n', 3)[3]
        + ''.join(cells[29]['source']).split('REGCOL =')[0].split('\n', 1)[1]).splitlines(keepends=True)}
    out = [title, md('\n'.join(head)), cells[1], shared]
    used |= {0, 1}
    for r in PLAN:
        if len(r) == 3:
            out.append(md(f'## {r[0]}　{r[1]}'))
            continue
        nid, ttl, doc, old, status, note, kind, payload = r
        label = f'Fig {nid[0]}{nid[1:]}' if nid[0].isdigit() and not nid.startswith('8') else nid
        hdr = [f'### {label} · {ttl}', '', '| 项目 | 内容 |', '|---|---|', f'| 对应文档条目 | {doc} |',
               f'| 旧编号 | {old} |', f'| 状态 | **{status}** |']
        if note:
            hdr.append(f'| 备注 | {note} |')
        if kind == 'ref':
            hdr += ['', f'图在 **{payload}** 的单元格中绘制（同一脚本输出），此处不重复。']
        elif kind == 'todo':
            hdr += ['', f'**占位（未计算）：** {payload}']
        elif kind == 'img':
            hdr += [''] + [f'![{alt}]({p})' for p, alt in payload]
        out.append(md('\n'.join(hdr)))
        if kind == 'old':
            for i in payload:
                assert i not in used, i
                used.add(i)
                c = cells[i]
                out.append(demote(c, old.split(' ')[0]) if c['cell_type'] == 'markdown' and ''.join(c['source']).startswith('#') else c)
    out.append(md('## 未纳入新结构的旧面板\n\n以下旧面板在新规划中没有对应位置；原样保留，待决定去留。'))
    for old, idx in UNPLACED:
        for i in idx:
            assert i not in used, i
            used.add(i)
            c = cells[i]
            out.append(demote(c, old) if c['cell_type'] == 'markdown' and ''.join(c['source']).startswith('#') else c)
    for i in (103, 104):
        used.add(i); out.append(cells[i])
    section_md = {2, 17, 34, 53, 66, 90}       # old section headings, replaced by the new ones
    missing = set(range(len(cells))) - used - section_md
    assert not missing, f'cells not placed: {sorted(missing)}'
    nb['cells'] = out
    NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    print(f'{len(cells)} → {len(out)} cells; panels {len(rows)}; status {counts}')


if __name__ == '__main__':
    main()
