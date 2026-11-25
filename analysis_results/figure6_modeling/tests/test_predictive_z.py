import numpy as np
from collections import defaultdict

from analysis_results.figure6_modeling.task1 import accumulate, table
from analysis_results.figure6_new.run_young_reference import explicit_loo_check, fit_position
from analysis_results.figure6_new.warped_delta import score


def test_calibration_counts_and_missing_values():
    totals = defaultdict(lambda: np.zeros(8))
    accumulate(totals, ("model", "CN", "all", "predictive"),
               np.array([-3., -2., 0., 1., 4., np.nan]))
    row = table(totals).iloc[0]
    assert row.n == 5
    np.testing.assert_allclose(
        [row.coverage_1, row.coverage_2, row.coverage_3, row.upper_tail_2, row.lower_tail_2],
        [0.4, 0.6, 0.8, 0.2, 0.2],
    )


def test_young_reference_gaussian_coverage():
    rng = np.random.default_rng(196)
    sex = np.arange(37) % 2
    thickness = rng.normal(2.5, 0.3, 37)
    counts = dict.fromkeys(("legacy", "predictive"), 0)
    for i in range(4000):
        y = 2 + sex + thickness + rng.normal(size=37)
        for method in counts:
            z = fit_position(y, sex, thickness, 10, method)["loo_z"]
            counts[method] += np.count_nonzero(np.abs(z) <= 2)
            if i == 0:
                assert explicit_loo_check(y, sex, thickness, z, method) < 1e-10
    assert abs(counts["predictive"] / 148000 - 0.9545) < 0.003
    assert abs(counts["legacy"] / 148000 - 0.935) < 0.005


def test_second_stage_matches_explicit_refits():
    rng = np.random.default_rng(15)
    age = rng.uniform(50, 75, 40)
    age[-1] = 60
    sex = np.arange(40) % 2
    x = np.column_stack([np.ones(40), age, sex, rng.normal(size=40)])
    y = x @ np.array([0.2, 0.03, 0.4, 0.5]) + rng.normal(size=40)
    cn = np.arange(40) < 39
    _, actual = score(y, x, cn)
    from scipy.stats import norm, t

    for i in range(len(y)):
        train = cn.copy()
        train[i] = False
        xt = x[train]
        beta = np.linalg.lstsq(xt, y[train], rcond=None)[0]
        df = len(xt) - x.shape[1]
        sd = np.linalg.norm(y[train] - xt @ beta) / np.sqrt(df)
        leverage = x[i] @ np.linalg.solve(xt.T @ xt, x[i])
        expected = norm.ppf(t.cdf((y[i] - x[i] @ beta) / (sd * np.sqrt(1 + leverage)), df))
        assert abs(actual[i] - expected) < 1e-10
