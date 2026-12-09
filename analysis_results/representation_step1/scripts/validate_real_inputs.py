"""Explicit full-depth PCA identity on all CN196 ico4 nodes and 13 alphas."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from run_analysis import transform, ridge_predictions, ALPHAS
from prepare_inputs import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expanded',action='store_true')
    args = parser.parse_args()
    alphas = np.logspace(-6,8,29) if args.expanded else ALPHAS
    path = ROOT/'outputs/inputs'
    cohort = pd.read_csv(path/'cohort.csv')
    column = np.load(path/'column_log_profiles.npy')
    cov = np.column_stack([np.ones(196),cohort.SUBJECT_SEX-1,cohort.protocol_p2,cohort.coverage_fraction])
    train, test = np.arange(156),np.arange(156,196)
    z = transform(column,cov,train)
    profiles = z[train].reshape(-1,21)
    _,basis = eigh(profiles.T@profiles)
    full, projected = z.reshape(196,-1),(z@basis).reshape(196,-1)
    first,_ = ridge_predictions(full@full.T,cohort.age_at_scan.to_numpy(),cov,train,test,alphas)
    second,_ = ridge_predictions(projected@projected.T,cohort.age_at_scan.to_numpy(),cov,train,test,alphas)
    error = float(np.abs(first-second).max())
    assert error < 1e-10
    result = {'status':'passed','n_nodes':4687,'n_depths':21,'n_train':156,'n_test':40,
              'n_alphas':len(alphas),'full_pca_explicit_prediction_max_error':error,
              'orthogonality_max_error':float(abs(basis.T@basis-np.eye(21)).max()),
              'protocol_counts':cohort.protocol.value_counts().to_dict(),
              'column_missing_fraction':float(np.isnan(column).mean()),
              'thickness_range':[cohort.global_mean_thickness.min(),cohort.global_mean_thickness.max()]}
    name = 'real_data_identity_expanded.json' if args.expanded else 'real_data_identity.json'
    (ROOT/'outputs/cohort_audit'/name).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
