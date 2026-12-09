"""Verify complete OOF coverage, fold isolation and stable source provenance."""
import argparse
import json
import numpy as np
import pandas as pd
from prepare_inputs import ROOT, digest
from run_analysis import NAMES, ALPHAS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expanded',action='store_true')
    args = parser.parse_args()
    folder = ROOT/('outputs/ridge_expanded' if args.expanded else 'outputs/ridge')
    alphas = np.logspace(-6,8,29) if args.expanded else ALPHAS
    cohort = pd.read_csv(ROOT/'outputs/inputs/cohort.csv').set_index('subject_id')
    people = set(cohort.index)
    source_hashes = set()
    for repeat in range(20):
        frame = pd.read_csv(folder/f'oof_repeat_{repeat:02d}.csv')
        assert len(frame)==3528 and frame.repeat.eq(repeat).all()
        assert set(frame.representation)==set(NAMES)
        assert not frame.duplicated(['analysis','representation','subject_id']).any()
        assert np.isfinite(frame[['age','prediction','baseline_prediction','alpha']]).all().all()
        np.testing.assert_allclose(frame.age,frame.subject_id.map(cohort.age_at_scan),atol=1e-12)
        for _,group in frame.groupby(['analysis','representation']):
            assert set(group.subject_id)==people
            assert set(group.outer_fold)==set(range(5))
        assert all(np.isclose(a,alphas,atol=0,rtol=1e-10).any() for a in frame.alpha.unique())
        splits = json.loads((folder/f'splits_repeat_{repeat:02d}.json').read_text())
        if args.expanded:
            original = ROOT/f'outputs/ridge/splits_repeat_{repeat:02d}.json'
            assert splits == json.loads(original.read_text()),'Expanded run changed CV splits'
            curves = pd.read_csv(folder/f'inner_alpha_curves_repeat_{repeat:02d}.csv')
            assert len(curves)==2*5*len(NAMES)*29
            for (analysis,fold,name),group in curves.groupby(['analysis','outer_fold','representation']):
                assert len(group)==29 and group.inner_mse.notna().all()
                selected = group.loc[group.inner_mse.idxmin(),'alpha']
                actual = frame.loc[frame.analysis.eq(analysis)&frame.outer_fold.eq(fold)&frame.representation.eq(name),'alpha'].unique()
                assert len(actual)==1 and np.isclose(actual[0],selected,atol=0,rtol=1e-10)
        assert len(splits)==60
        for analysis in ['primary','thickness_adjusted']:
            records = [s for s in splits if s['analysis']==analysis]
            for fold in range(5):
                outer = next(s for s in records if s['outer_fold']==fold and s['inner_fold']==-1)
                train,test = set(outer['train_ids']),set(outer['validation_ids'])
                assert not train&test and train|test==people
                inner_validation = []
                for item in [s for s in records if s['outer_fold']==fold and s['inner_fold']>=0]:
                    it,iv = set(item['train_ids']),set(item['validation_ids'])
                    assert not it&iv and it|iv==train
                    assert not (it|iv)&test
                    inner_validation.extend(iv)
                assert len(inner_validation)==len(train) and set(inner_validation)==train
                observed = frame[frame.analysis.eq(analysis)&frame.outer_fold.eq(fold)]
                assert set(observed.subject_id)==test
        pca = pd.read_csv(folder/f'pca_repeat_{repeat:02d}.csv')
        assert len(pca)==60 and pca.orthogonality_error.max()<1e-8
        fractions = pca[[f'variance_k{k}' for k in range(1,22)]].to_numpy()
        assert (np.diff(fractions,axis=1)>=-1e-12).all()
        np.testing.assert_allclose(fractions[:,-1],1.,atol=1e-12)
        metadata = json.loads((folder/f'run_metadata_repeat_{repeat:02d}.json').read_text())
        assert metadata['status']=='complete' and not metadata['smoke']
        if args.expanded:
            old_meta = json.loads((ROOT/f'outputs/ridge/run_metadata_repeat_{repeat:02d}.json').read_text())
            assert metadata['input_sha256']==old_meta['input_sha256'],'Expanded run changed feature inputs'
        np.testing.assert_allclose(metadata['alpha_grid'],alphas,atol=0,rtol=1e-10)
        source_hashes.add(metadata['source_sha256'])
    snapshot = ROOT/'archive/narrow_grid_source/scripts/run_analysis.py'
    expected_source = ROOT/'scripts/run_analysis.py' if args.expanded or not snapshot.exists() else snapshot
    assert source_hashes=={digest(expected_source)}
    result = {'status':'passed','repeats':20,'n_subjects':196,'representations':len(NAMES),
              'analyses':2,'total_oof_predictions':70560,'fold_isolation_verified':True,
              'source_consistency_verified':True,'identical_to_original_splits':bool(args.expanded)}
    name = 'output_validation_expanded.json' if args.expanded else 'output_validation.json'
    (ROOT/'outputs/cohort_audit'/name).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
