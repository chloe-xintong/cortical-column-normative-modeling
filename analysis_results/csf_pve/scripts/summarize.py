"""Report complete or partial FAST and pre-sampling mask-boundary audits."""
import argparse
import json
from pathlib import Path
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from run_subject import ROOT,sha,save_json


def table(frame):
    def cell(v):
        if isinstance(v,(float,np.floating)):
            return f'{v:.5g}' if np.isfinite(v) else 'NA'
        return str(v).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['audit','fast','all'],default='all')
    parser.add_argument('--allow-incomplete',action='store_true')
    args=parser.parse_args()
    started=time.time()
    generated_at=datetime.now(ZoneInfo('America/New_York')).isoformat(timespec='seconds')
    manifest=ROOT/'outputs/subject_manifest_327.csv'
    cohort=pd.read_csv(manifest)
    target=ROOT/'outputs/summary';target.mkdir(exist_ok=True)
    statuses=[];voxels=[];depths=[];fast_rows=[];hashes={}
    for row in cohort.itertuples():
        folder=ROOT/'outputs/subjects'/row.subject_id
        status={'subject_id':row.subject_id,'input_complete':row.input_complete,
                'in_valid325':row.in_valid325,'registration_qc_pass320':row.registration_qc_pass320,
                'in_coverage95_313':row.in_coverage95_313,'in_CN196':row.in_CN196,
                'boundary_status':'pending_or_failed','fast_status':'pending_or_failed'}
        if (folder/'boundary_metadata.json').is_file():
            p=folder/'boundary_metadata.json';meta=json.loads(p.read_text());hashes[str(p)]=sha(p)
            status['boundary_status']=meta['status']
            voxels.append(pd.read_csv(folder/'md_mask_boundary.csv'))
            if (folder/'depth_md_mask_audit.csv').is_file():
                depths.append(pd.read_csv(folder/'depth_md_mask_audit.csv'))
        if (folder/'fast_metadata.json').is_file():
            p=folder/'fast_metadata.json';meta=json.loads(p.read_text());hashes[str(p)]=sha(p)
            status['fast_status']=meta['status']
            status['csf_pve_0']=meta['pve_classes'][0]['path']
            passed=(meta['t1_class_intensity_order_csf_gm_wm'] and
                    meta['max_abs_pve_sum_minus_one_in_t1_support']<1e-3 and
                    meta['n_pve_nonzero_outside_t1_support']==0)
            status['pve_qc_pass']=bool(passed)
            fast_rows.append({'subject_id':row.subject_id,'pve_qc_pass':bool(passed),
                'fsl_version':meta['fsl_version'],
                'max_abs_pve_sum_error':meta['max_abs_pve_sum_minus_one_in_t1_support'],
                'csf_t1_mean':meta['pve_classes'][0]['weighted_t1_mean'],
                'gm_t1_mean':meta['pve_classes'][1]['weighted_t1_mean'],
                'wm_t1_mean':meta['pve_classes'][2]['weighted_t1_mean'],
                'csf_pve_0':meta['pve_classes'][0]['path']})
        for stage in ['all','audit','fast']:
            p=folder/f'run_metadata_{stage}.json'
            if p.is_file():
                m=json.loads(p.read_text())
                if m['status']=='failed':status[f'{stage}_error']=m.get('error','unknown')
        statuses.append(status)
    status=pd.DataFrame(statuses)
    status.to_csv(target/'subject_status_327.csv',index=False)
    n_audit=int(status.boundary_status.isin(['complete','volume_complete_profiles_missing']).sum())
    n_fast=int(status.fast_status.eq('complete').sum())
    if not args.allow_incomplete:
        if args.stage in ['audit','all'] and n_audit!=327:raise RuntimeError(f'Only {n_audit}/327 boundary audits complete')
        if args.stage in ['fast','all'] and n_fast!=327:raise RuntimeError(f'Only {n_fast}/327 FAST outputs complete')
    body=['# CSF PVE 与 MD 掩膜边界检查','',f'327 人处理名单；边界检查完成 {n_audit}/327，FAST 完成 {n_fast}/327。QC 未通过者保留并标记。没有进行 CSF 深度采样。','',
          f'汇总时间：{generated_at}。计数为本次汇总的快照；批处理结束后由收集任务自动更新。','',
          '## 数据与处理','',
          'FAST 固定使用 `/home/apps/fsl/6.0.7.6/bin/fast -t 1 -n 3`，避开默认命令中指向旧安装目录的包装脚本。输入为 FreeSurfer `nu.mgz` 乘以 `brainmask.mgz>0`，不套用 DWI 掩膜。PVE 保持 T1 体积的图像几何，pve_0 对应 T1 低信号的 CSF 类，并检查三类强度顺序、概率范围及概率和。', '',
          'MD 与 DWI 掩膜要求相同体素网格和 affine；内外边界各为六邻接一体素层。深度审计使用 full-fsaverage 全分析节点，不限于 ico4。profile 为 pial→white，索引 0 最外层，索引 20 最内层；同时报告最外 0–20% 深度。保留清洗前后结果，主计数不先按 column_valid 过滤，另报告保留列子集，避免清洗掩盖原始失败。','']
    if voxels:
        v=pd.concat(voxels,ignore_index=True)
        v.to_csv(target/'all_subjects_md_mask_boundary.csv',index=False)
        totals=v.groupby('region')[['n','n_nonfinite','n_zero','n_negative']].sum().reset_index()
        body+=['## 体素边界 MD','',table(totals),'',
               '掩膜外 0 可为计算或掩膜填充值，不能解释为真实低扩散。非有限值与负值分别报告；没有修改或重新清洗原始 MD。','']
        exterior=v[v.region.eq('outer_boundary_6conn')]
        body+=[f'外边界全为 0 的受试者为 {int(exterior.n_zero.eq(exterior.n).sum())}/{len(exterior)}；这是支持范围/填充值现象，不能视为有效组织 MD。','']
    if depths:
        d=pd.concat(depths,ignore_index=True)
        d.to_csv(target/'all_subjects_depth_md_mask_audit.csv',index=False)
        count_cols=[c for c in d.columns if c.startswith('n_') or c.endswith('_n') or '_n_' in c]
        pooled=d.groupby(['depth_index','depth_fraction_pial_to_white'])[count_cols].sum().reset_index()
        pooled.to_csv(target/'depth_counts_pooled.csv',index=False)
        outer=d[d.depth_index.eq(0)].groupby('subject_id')[count_cols].sum().reset_index()
        outer=cohort[['subject_id','in_coverage95_313','in_CN196']].merge(outer,on='subject_id',how='left',validate='one_to_one')
        outer.to_csv(target/'outermost_subject_summary.csv',index=False)
        columns=['subject_id','n_analysis_mapping','raw_n_zero','raw_n_nonfinite','raw_n_negative','clean_n_nonfinite',
                 'retained_clean_n_zero','retained_clean_n_nonfinite','retained_clean_n_negative',
                 'n_mixed_mask_interpolation_stencil','n_nearest_outside_dwi_mask']
        counts=[]
        for c in columns[2:]:
            counts.append({'issue':c,'subjects_with_issue':int((outer[c]>0).sum()),'total_outer_samples':int(outer[c].sum())})
        body+=['## 最外层与插值支持','',f'深度 profile 可检查 {d.subject_id.nunique()}/327 人。缺失 profile 的受试者仍保留体素边界和 FAST 结果。','',table(pd.DataFrame(counts)),'',
               'mask 插值占有率介于 0 和 1 表示三线性采样模板跨越 DWI 掩膜边界，即使最近体素在掩膜内，也可能混入掩膜外填充值。上述 stencil 计数基于全部 analysis-mask 和 mapping-valid 列，不等同于清洗后保留列的冲突数。清洗后完整 profile 为 NaN 可能是整列排除，不应一律当作原始 MD 缺失。','']
        body+=[f'清洗后保留列最外层：0 值 {int(outer.retained_clean_n_zero.sum())} 个，非有限值 {int(outer.retained_clean_n_nonfinite.sum())} 个，负值 {int(outer.retained_clean_n_negative.sum())} 个。有效值检查不能证明没有 CSF 部分容积效应，也不能证明插值模板全部位于 DWI 掩膜内。','']
        strata=[]
        for label,keep in [('all327',outer.subject_id.notna()),('coverage313',outer.in_coverage95_313),('CN196',outer.in_CN196)]:
            group=outer[keep]
            strata.append({'population':label,'subjects':len(group),'profiles_available':int(group.raw_n.notna().sum()),
                'subjects_raw_zero':int((group.raw_n_zero>0).sum()),
                'subjects_raw_nonfinite':int((group.raw_n_nonfinite>0).sum()),
                'subjects_raw_negative':int((group.raw_n_negative>0).sum()),
                'subjects_mixed_mask_stencil':int((group.n_mixed_mask_interpolation_stencil>0).sum())})
        strata=pd.DataFrame(strata);strata.to_csv(target/'outermost_qc_strata.csv',index=False)
        body+=['### QC 分层的最外层原始值检查','',table(strata),'']
    if fast_rows:
        f=pd.DataFrame(fast_rows);f.to_csv(target/'fast_pve_quality.csv',index=False)
        body+=['## FAST 输出','',f'完成 {len(f)}/327 人，数值 QC 通过 {int(f.pve_qc_pass.sum())}/{len(f)}。每人 CSF 文件路径见 `fast_pve_quality.csv` 与 `subject_status_327.csv`。','']
    body+=['## 后续采样的限制','',
           '边界检查先于任何 CSF 深度采样。本次仅生成 T1 空间 PVE 和审计 MD 支持范围，没有将 CSF 重采样到 DWI，也没有沿 cortical column 取 CSF 值。T1 脑提取支持范围外的 PVE 为结构性零，不能据此判断真实 CSF 缺如。实际 CSF 与 DWI 掩膜的空间冲突还需正确配准后核对；MD 边界风险本身不是组织分类证据。','',
           '全部逐深度计数、QC 分层标记、输入 SHA256、FAST 命令与计算节点记录均保存在 `outputs/`。','']
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/csf_and_boundary_report.md').write_text('\n'.join(body))
    save_json(target/'run_metadata.json',{'n_subjects':327,'boundary_complete':n_audit,'fast_complete':n_fast,
              'stage':args.stage,'allow_incomplete':args.allow_incomplete,'manifest_sha256':sha(manifest),
              'generated_at_America_New_York':generated_at,
              'source_sha256':sha(__file__),'subject_metadata_sha256':hashes,'csf_sampling_performed':False,
              'elapsed_seconds':time.time()-started})
    print(json.dumps({'boundary_complete':n_audit,'fast_complete':n_fast,'report':str(ROOT/'reports/csf_and_boundary_report.md')}))


if __name__=='__main__':
    main()
