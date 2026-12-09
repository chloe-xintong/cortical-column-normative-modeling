import numpy as np

from analysis_results.figure6_modeling.stage2_warp_oof import score_position, stratified_folds


def test_fold_balance_and_reproducibility():
    age = np.linspace(50, 78, 156)
    sex = np.repeat([1, 2], [72, 84])
    folds = stratified_folds(age, sex)
    np.testing.assert_array_equal(folds, stratified_folds(age, sex))
    assert np.ptp(np.bincount(folds)) <= 1
    for level in (1, 2):
        subset = folds[sex == level]
        assert np.ptp(np.bincount(subset)) <= 1
        for start in range(0, len(subset) - 4, 5):
            assert len(np.unique(subset[start:start + 5])) == 5


def test_controls_never_train_on_their_fold_and_patients_use_all_controls():
    rng = np.random.default_rng(146)
    age = rng.uniform(50, 78, 158)
    sex = np.arange(158) % 2
    design = np.column_stack([np.ones(158), age, sex, rng.normal(size=158)])
    response = np.arange(158, dtype=float)
    folds = np.r_[stratified_folds(age[:156], sex[:156]), -1, -1]
    calls = []

    def fake_warp(y_train, x_train, y_test, x_test):
        calls.append((y_train.astype(int), y_test.astype(int)))
        return np.ones(len(y_test))

    raw, warped, failures = score_position(response, design, folds, warp=fake_warp)
    assert failures == 0 and np.isfinite(raw).all() and np.isfinite(warped).all()
    assert len(calls) == 6
    for fold, (train, test) in enumerate(calls[:5]):
        np.testing.assert_array_equal(test, np.flatnonzero(folds == fold))
        np.testing.assert_array_equal(train, np.flatnonzero((folds >= 0) & (folds != fold)))
    np.testing.assert_array_equal(calls[-1][0], np.arange(156))
    np.testing.assert_array_equal(calls[-1][1], [156, 157])
