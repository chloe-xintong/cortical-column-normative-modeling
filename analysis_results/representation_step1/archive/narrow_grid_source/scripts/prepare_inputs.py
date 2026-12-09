"""Rebuild log-before-pooling features for the frozen Figure 5 CN196 cohort."""
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'analysis_results/representation_step1'
FEATURE = Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs/features')
PROFILES = Path('/mnt/newStor/paros/paros_WORK/xintong/results/fsaverage_result/columns')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    started = time.time()
    out = ROOT / 'outputs/inputs'
    out.mkdir(parents=True, exist_ok=True)
    paths = [FEATURE / 'subject_order.csv', FEATURE / 'subject_coverage.csv',
             REPO / 'analysis_results/figure5/cohort_selection/outputs/figure5_primary_metadata_cn.csv',
             REPO / 'analysis_results/figure6_modeling/outputs/pre_fig7_checks/dwi_protocol_by_participant.csv',
             REPO / 'data_preparation/data_inventory/adrc_data_inventory_harmonized.csv',
             FEATURE / 'feature_metadata/features_regional_profile.csv',
             FEATURE / 'matrices/X_ico4_md.npy', Path(__file__)]
    order, coverage, clinical, protocol, inventory, regions = [pd.read_csv(p) for p in paths[:6]]
    cohort = order.merge(coverage, on='row_index', validate='one_to_one', sort=False)
    cohort = cohort.merge(clinical[['subject_id', 'SUBJECT_SEX']], on='subject_id', validate='one_to_one', sort=False)
    cohort = cohort.merge(protocol[['subject_id', 'protocol']], on='subject_id', how='left', validate='one_to_one', sort=False)
    # Assign missing codes by acquisition signature, preserving the original P1/P2 labels.
    fields = ['EffectiveEchoSpacing', 'TotalReadoutTime', 'EchoTime', 'RepetitionTime',
              'AcquisitionMatrixPE', 'ReconMatrixPE', 'MultibandAccelerationFactor', 'PhaseEncodingDirection']
    reference = protocol.groupby('protocol')[fields].first()
    inventory = inventory.set_index('subject')
    for i in cohort.index[cohort.protocol.isna()]:
        sidecar = Path(inventory.loc[cohort.loc[i, 'subject_id'], 'dwi_json_path'])
        paths.append(sidecar)
        meta = json.loads(sidecar.read_text())
        matched = []
        for code, row in reference.iterrows():
            def equal(k):
                a, b = meta.get(k), row[k]
                try:
                    return bool(np.isclose(float(a), float(b), rtol=1e-6, atol=1e-10))
                except (ValueError, TypeError):
                    return str(a) == str(b)
            if all(equal(k) for k in fields):
                matched.append(code)
        if len(matched) != 1:
            raise ValueError(f'Cannot resolve protocol for {cohort.loc[i, "subject_id"]}: {matched}')
        cohort.loc[i, 'protocol'] = matched[0]
    cohort['protocol_p2'] = cohort.protocol.eq('P2').astype(float)
    assert len(cohort) == 196 and cohort.coverage_ge_0_95.all()
    assert cohort.subject_id.tolist() == order.subject_id.tolist()
    raw = np.load(paths[6], mmap_mode='r')
    if np.any(np.isfinite(raw) & (raw <= 0)):
        raise ValueError('Nonpositive finite MD')
    np.save(out / 'column_log_profiles.npy', np.log(raw.astype(float)).reshape(196, 4687, 21))
    region_keys = regions.drop_duplicates(['hemisphere', 'dk_label_id'])[['hemisphere', 'dk_label_id']]
    regional = np.full((196, 68, 21), np.nan)
    thickness = []
    for i, sid in enumerate(cohort.subject_id):
        tsum, tcount = 0., 0
        for hemi in ['lh', 'rh']:
            path = PROFILES / sid / 'profiles' / f'{sid}_{hemi}_md_profiles.npz'
            paths.append(path)
            with np.load(path) as z:
                md = z['profiles'].astype(float)
                mask = z['in_analysis_mask'].astype(bool)
                valid = mask & z['column_valid'].astype(bool)
                labels = z['template_label_id']
                thick = z['cortical_thickness'].astype(float)
            if np.any(np.isfinite(md[valid]) & (md[valid] <= 0)):
                raise ValueError(f'Nonpositive MD in {sid} {hemi}')
            logged = np.full_like(md, np.nan)
            logged[valid] = np.log(md[valid])
            for j, key in enumerate(region_keys.itertuples(index=False)):
                if key.hemisphere == hemi:
                    regional[i, j] = np.nanmean(logged[valid & (labels == key.dk_label_id)], axis=0)
            keep = mask & np.isfinite(thick) & (thick > 0)
            tsum += thick[keep].sum()
            tcount += keep.sum()
        thickness.append(tsum / tcount)
        # Hash each source while it is hot in the filesystem cache.
        if i % 10 == 0:
            print(f'prepared {i+1}/196', flush=True)
    cohort['global_mean_thickness'] = thickness
    cohort.to_csv(out / 'cohort.csv', index=False)
    np.save(out / 'regional_log_profiles.npy', regional)
    metadata = {'status': 'complete', 'n_subjects': 196, 'protocol_counts': cohort.protocol.value_counts().to_dict(),
                'protocol_rule': 'P2 versus P1/P3/P4; fixed CN196 retained',
                'regional_rule': 'log valid vertex MD, then equal-vertex regional mean per depth; equal-depth mean for scalar',
                'thickness_rule': 'mean positive finite full-fsaverage cortical_thickness within bilateral analysis mask; sensitivity only',
                'inputs': {str(p): digest(p) for p in paths},
                'git_hash': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
                'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'started_epoch': started, 'elapsed_seconds': time.time()-started}
    (out / 'run_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
