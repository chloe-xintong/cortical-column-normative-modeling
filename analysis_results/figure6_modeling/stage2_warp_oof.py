"""Age- and sex-stratified older-control OOF and patient predictive scoring."""
import warnings

import numpy as np

from analysis_results.figure6_new.run_young_reference import predictive_z

SEED = 196
N_FOLDS = 5


def stratified_folds(age, sex, seed=SEED):
    """Randomly distribute consecutive age blocks within each sex across folds."""
    rng = np.random.default_rng(seed)
    labels = np.full(len(age), -1, dtype=int)
    if not np.isfinite(age).all() or not np.isfinite(sex).all():
        raise ValueError("Age and sex must be finite for fold assignment")
    offset = 0
    for level in np.unique(sex):
        rows = rng.permutation(np.flatnonzero(sex == level))
        rows = rows[np.argsort(age[rows], kind="stable")]
        for start in range(0, len(rows), N_FOLDS):
            block = rows[start:start + N_FOLDS]
            if len(block) == N_FOLDS:
                labels[block] = rng.permutation(N_FOLDS)
            else:
                labels[block] = rng.permutation((np.arange(len(block)) + offset) % N_FOLDS)
                offset += len(block)
    return labels


def gaussian_scores(y_train, x_train, y_test, x_test):
    beta, _, rank, _ = np.linalg.lstsq(x_train, y_train, rcond=None)
    df = len(y_train) - x_train.shape[1]
    if rank != x_train.shape[1] or df <= 0:
        return np.full(len(y_test), np.nan)
    residual = y_train - x_train @ beta
    leverage = np.square(x_test @ np.linalg.pinv(x_train)).sum(axis=1)
    scale = np.sqrt((residual @ residual / df) * (1 + leverage))
    with np.errstate(divide="ignore", invalid="ignore"):
        return predictive_z((y_test - x_test @ beta) / scale, df)


def warped_scores(y_train, x_train, y_test, x_test):
    from pcntoolkit import BLR
    from xarray import DataArray

    # Design order is intercept, age, sex, thickness. BLR adds its own intercept.
    continuous = [3, 1]
    center, spread = x_train[:, continuous].mean(axis=0), x_train[:, continuous].std(axis=0)
    center_y, spread_y = y_train.mean(), y_train.std()
    if min(*spread, spread_y) <= 0:
        raise ValueError("Degenerate training scale")

    def covariates(x):
        return DataArray(np.column_stack([x[:, 2], (x[:, continuous] - center) / spread]),
                         dims=("observations", "covariates"))

    def batch(size):
        return DataArray(np.zeros((size, 1), dtype=int),
                         dims=("observations", "batch_effect_dims"))

    def response(y):
        return DataArray((y - center_y) / spread_y, dims=("observations",))

    model = BLR(name="figure6_stage2_oof", heteroskedastic=False, ard=False,
                optimizer="l-bfgs-b", n_iter=100, tol=1e-3,
                warp_name="WarpSinhArcsinh", warp_reparam=True)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        model.fit(covariates(x_train), batch(len(y_train)),
                  {"dummy_batch_effect": {"0": 0}}, response(y_train))
        z = np.asarray(model.forward(covariates(x_test), batch(len(y_test)), response(y_test)))
    if type(model.warp).__name__ != "WarpSinhArcsinh" or not np.isfinite(model.nlZ):
        raise ValueError("Invalid warped fit")
    return z


def score_position(y, x, folds, supported_age=(41., 78.), warp=warped_scores):
    """Each CN gets its fold prediction; patients use a single all-CN fit."""
    raw = np.full(len(y), np.nan)
    warped = raw.copy()
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    cn = folds >= 0
    failures = 0
    for fold in [*range(N_FOLDS), -1]:
        train = valid & cn & (folds != fold)
        test = valid & (folds == fold)
        if fold == -1:
            test &= (x[:, 1] >= supported_age[0]) & (x[:, 1] <= supported_age[1])
        if not test.any() or train.sum() < 10 or np.linalg.matrix_rank(x[train]) != x.shape[1]:
            continue
        raw[test] = gaussian_scores(y[train], x[train], y[test], x[test])
        try:
            warped[test] = warp(y[train], x[train], y[test], x[test])
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            failures += 1
    return raw, warped, failures
