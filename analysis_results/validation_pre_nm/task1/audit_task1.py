"""STOP1 read-only source audit; no new models or preprocessing."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,subprocess,sys
import numpy as np
import pandas as pd
import nibabel as nib

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
sys.path.insert(0,str(ROOT.parent))
from cohort_config import load_cohort,CONFIG


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    timestamp=datetime.now(ZoneInfo('America/New_York')).isoformat()
    files=[CONFIG,REPO/'docs/pre_normative_validations_instructions.md']
    a,b,c=[pd.read_csv(REPO/'manifests'/f) for f in ['figure4_valid_325_subjects.csv','figure4_registration_qc_pass_320_subjects.csv','figure4_coverage95_pass_313_subjects.csv']]
    metadata=REPO/'analysis_results/figure5/cohort_selection/outputs/cohort_manifest.csv';clinical=pd.read_csv(metadata);files.append(metadata)
    original_path=REPO/'analysis_results/spatial_scale_cn194/outputs/inputs/cohort.csv'
    imaging=pd.read_csv(original_path);files.append(original_path)
    assert len(imaging)==194 and imaging.subject_id.nunique()==194
    assert set(imaging.subject_id)<=set(c.subject_id)
    assert set(a.subject_id)-set(b.subject_id)=={'D0128','D0163','D0248','D0296','D0388'}
    before=set(imaging.subject_id)|{'D0271','D0285'}
    selected=clinical[clinical.subject_id.isin(c.subject_id)]
    strict=selected[selected.cn_at_scan.eq(True)]
    eligible=selected[selected.figure5_primary_eligible.eq(True)]
    assert set(eligible.subject_id)==before
    imaging=imaging.drop(columns=['SUBJECT_SEX'],errors='ignore')
    imaging.to_csv(ROOT/'cohort_imaging_194.csv',index=False)
    demopath=ROOT/'demographics.csv'
    if not demopath.exists():
        demo=pd.read_csv(original_path)[['subject_id','SUBJECT_SEX']].rename(columns={'SUBJECT_SEX':'sex_code'})
        demo['source']='Figure5 matched clinical metadata; D0343=9 awaiting adjudication'
        demo.to_csv(demopath,index=False)
    active=load_cohort(True);assert len(active) in [193,194]
    active.to_csv(ROOT/'cohort_sex_complete.csv',index=False)
    flow=pd.DataFrame([('complete Option3',len(a)),('manual registration QC',len(b)),('coverage >=95%',len(c)),('strict CN at matched visit before Figure5 visit-match rule',len(strict)),('Figure5 primary visit-match rule retained',len(eligible)),('source-image exclusions D0271 D0285',len(imaging)),('valid sex covariate; D0343 pending',len(active))],columns=['step','n'])
    flow.to_csv(ROOT/'cohort_flow.csv',index=False)
    selected[~selected.subject_id.isin(before)].to_csv(ROOT/'coverage313_outside_original_CN196.csv',index=False)
    strict[~strict.subject_id.isin(before)].to_csv(ROOT/'strict_CN_excluded_by_visit_rules.csv',index=False)
    protocol_path=REPO/'analysis_results/figure6_modeling/outputs/pre_fig7_checks/dwi_protocol_by_participant.csv';protocol=pd.read_csv(protocol_path);files.append(protocol_path)
    pmap=dict(zip(protocol.subject_id,protocol.protocol));pmap.update(dict(zip(pd.read_csv(original_path).subject_id,pd.read_csv(original_path).protocol)))
    inventory_path=REPO/'data_preparation/data_inventory/adrc_data_inventory_harmonized.csv';inv=pd.read_csv(inventory_path);files.append(inventory_path)
    canonical=dict(zip(inv.subject,inv.dwi_json_path));rawbase=Path('/mnt/newStor/paros/paros_WORK')
    roots=[rawbase/'tmp_ADRC_MUSE',rawbase/'xintong/data/ADRC_raw_data',rawbase/'ADRC_inputs',rawbase/'QIAL_DB/azurefiles/nifti']
    search=[];bvals=[];candidates=[]
    for root in roots:
        count=0;errors=[]
        if root.exists():
            for folder,dirs,names in os.walk(root,followlinks=False,onerror=lambda e:errors.append(str(e))):
                for name in names:
                    count+=1;path=Path(folder)/name
                    if name.endswith('.bval'):bvals.append(path)
                    if path.suffix.lower() in ['.dcm','.ima','.7'] or (name.startswith('P') and name[1:].split('.')[0].isdigit()):candidates.append(str(path))
                if count>=100000:errors.append('100000 file search cap reached');break
        search.append(dict(root=str(root),exists=root.exists(),files_scanned=count,errors='; '.join(errors)))
    pd.DataFrame(search).to_csv(ROOT/'raw_search_scope.csv',index=False)
    print('raw folder search complete',search,flush=True)
    pd.DataFrame({'candidate_raw_header_path':candidates}).to_csv(ROOT/'raw_header_candidates.csv',index=False)
    scans=[]
    lookup=clinical.set_index('subject_id')
    for bv in bvals:
        jp=bv.with_suffix('.json');ni=bv.with_suffix('.nii.gz')
        if not jp.exists() or not ni.exists():continue
        try:
            values=np.loadtxt(bv).ravel()
            if len(values)<6 or values.max()<100:continue
            j=json.loads(jp.read_text());sid=next((part[:5] for part in jp.parts if len(part)>=5 and part[0]=='D' and part[1:5].isdigit()),None)
            if sid is None:continue
            head=nib.load(ni)
            if len(head.shape)!=4 or head.shape[3]!=len(values):continue
            uid=j.get('SeriesInstanceUID') or f"{j.get('StudyDate','unknown')}|{j.get('SeriesNumber','unknown')}|{bv.name}"
            when=j.get('AcquisitionDateTime') or j.get('StudyDate','')
            cp=canonical.get(sid,'');iscanonical=bool(cp) and Path(str(cp)).exists() and Path(str(cp)).resolve()==jp.resolve()
            # Identical source series copied to different folders is not a repeat scan.
            canonical_uid=''
            if cp and Path(str(cp)).exists():canonical_uid=json.loads(Path(str(cp)).read_text()).get('SeriesInstanceUID','')
            same_series=iscanonical or bool(canonical_uid and canonical_uid==j.get('SeriesInstanceUID'))
            scans.append(dict(subject_id=sid,series_uid=uid,scan_datetime=when,protocol=pmap.get(sid,'unknown') if same_series else 'unverified_for_this_scan',
                diagnosis_at_QIAL_matched_visit=lookup.loc[sid,'diagnosis_at_scan'] if sid in lookup.index else 'unknown',
                scan_specific_diagnosis='not independently matched for alternative scans',
                qc_status='canonical scan: registration and coverage pass' if same_series and sid in set(c.subject_id) else 'not established for this scan',
                canonical_series=same_series,nifti_path=str(ni),sidecar_path=str(jp),bval_path=str(bv),
                stored_shape=str(head.shape),stored_voxel_mm=str(tuple(float(z) for z in head.header.get_zooms()[:3])),
                AcquisitionMatrix=j.get('AcquisitionMatrix','unknown'),AcquisitionMatrixPE=j.get('AcquisitionMatrixPE','unknown'),
                ReconMatrixPE=j.get('ReconMatrixPE','unknown'),PixelSpacing=json.dumps(j.get('PixelSpacing','unknown')),
                SliceThickness=j.get('SliceThickness','unknown'),SpacingBetweenSlices=j.get('SpacingBetweenSlices','unknown'),
                ReconstructionDiameter=j.get('ReconstructionDiameter','unknown'),PatientSex=j.get('PatientSex','unknown')))
        except Exception as e:search.append(dict(root=str(bv),exists=True,files_scanned=0,errors=str(e)))
    scans=pd.DataFrame(scans);scans.to_csv(ROOT/'dwi_file_inventory.csv',index=False)
    unique=scans.sort_values('canonical_series',ascending=False).drop_duplicates(['subject_id','series_uid']).copy()
    unique['available_dwi_series_for_subject']=unique.groupby('subject_id').series_uid.transform('size')
    unique.to_csv(ROOT/'dwi_unique_scan_inventory.csv',index=False)
    repeated=unique[unique.available_dwi_series_for_subject>=2].copy()
    if len(repeated):
        date=pd.to_datetime(repeated.scan_datetime,errors='coerce',utc=True)
        repeated['interval_days_from_first']=(date-date.groupby(repeated.subject_id).transform('min')).dt.total_seconds()/86400
    else:repeated['interval_days_from_first']=pd.Series(dtype=float)
    repeated.to_csv(ROOT/'repeat_scan_inventory.csv',index=False)
    # Converted proxies are explicitly separated from unavailable original headers.
    sample=unique[unique.canonical_series & unique.protocol.ne('unknown')].sort_values('subject_id').groupby('protocol').head(2)
    sample.to_csv(ROOT/'protocol_converted_header_proxies.csv',index=False)
    reasons=pd.DataFrame([dict(subject_id='D0271',decision='source_image_structural_abnormality',basis='T1 and raw DWI left posterior medial CSF-like structural alteration; see QC REPORT',reviewer='not identified in available signed review record',exact_decision_time='not recorded',earliest_verified_written_commit='13caf6a (2026-11-25), author Xintong Xu; documents decision, does not identify reviewer',preceded_any_MD_results='No: QC was triggered by prior regional MD/z tail findings; source images provide independent imaging evidence'),dict(subject_id='D0285',decision='source_image_structural_abnormality',basis='manual review checklist: confirmed structural missing tissue',reviewer='not identified in available signed review record',exact_decision_time='not recorded',earliest_verified_written_commit='13caf6a (2026-11-25) review queue lists confirmed exclusion; author Xintong Xu',preceded_any_MD_results='cannot establish from available records')])
    reasons.to_csv(ROOT/'source_image_exclusion_provenance.csv',index=False)
    qpaths=[REPO/'analysis_results/supplement_figure6/qc/D0271/REPORT.md',REPO/'analysis_results/supplement_figure6/qc/manual_source_image_review/review_checklist.csv',REPO/'analysis_results/supplement_figure6/scripts/prepare_source_image_review_queue.py']
    files+=qpaths
    summary=dict(n_imaging=194,n_sex_complete=len(active),D0343_pending='D0343' not in set(active.subject_id),strict_CN_in_313=len(strict),visit_filtered_CN=len(eligible),
        dwi_file_copies=len(scans),unique_dwi_series=len(unique),subjects_with_repeat_series=int(repeated.subject_id.nunique()),raw_header_candidates=len(candidates),
        native_1mm_acquisition_conclusion='无法确定：在已检索路径中未取得 DICOM/GE 原始头；已导出转换后 JSON/BXH 线索，不能据其推断原生或零填充',
        scope='available converted-data folders searched; QIAL precomputed tiles/thumbnails excluded as derived data; not a claim that no repeats/raw headers exist on any external storage')
    (ROOT/'audit_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    meta=dict(status='STOP1 audit complete; awaiting confirmation; no task2-10 calculation started',timestamp=timestamp,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),registration_commit='f96fcaf',config_hash=sha(CONFIG),random_seed=20261202,n_subjects_imaging=194,n_subjects_with_sex=len(active),D0343='待定',input_sha256={str(p):sha(p) for p in files},protected_directories_modified=False)
    (ROOT/'run_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print(flow.to_string(index=False))


if __name__=='__main__':main()
