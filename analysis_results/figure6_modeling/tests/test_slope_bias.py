import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.a1_compare import paired_bootstrap
from analysis_results.figure6_modeling.slope_bias import column_statistics, permuted


def test_column_statistics_match_numpy():
    rng = np.random.default_rng(0)
    n, k = 37, 50
    thick = rng.uniform(2, 3, (n, k))
    sex = (rng.random((n, k)) < 0.5).astype(float)
    z = 0.8 * (thick - thick.mean(0)) + rng.normal(size=(n, k)) + 0.5 * sex
    z[0, 0] = np.nan
    r, diff, count = column_statistics(z, thick, sex)
    for j in (0, 7):
        ok = np.isfinite(z[:, j])
        np.testing.assert_allclose(r[j], np.corrcoef(z[ok, j], thick[ok, j])[0, 1], rtol=1e-12)
        s = sex[ok, j] == 1
        np.testing.assert_allclose(diff[j], z[ok, j][s].mean() - z[ok, j][~s].mean(), rtol=1e-12)
    assert count[0] == n - 1 and count[1] == n
    # Shift invariance: correlation with thickness - x̄ equals correlation with thickness.
    np.testing.assert_allclose(column_statistics(z, thick - 2.4, sex)[0], r)


def test_permutation_reference_has_noise_sd():
    rng = np.random.default_rng(1)
    n, k = 37, 20000
    thick = rng.normal(size=(n, k))
    sex = (np.arange(n)[:, None] % 2).astype(float) * np.ones((1, k))
    z = 2 * thick + rng.normal(size=(n, k))
    r, _, _ = permuted(z, thick, sex)
    np.testing.assert_allclose(np.std(r), 1 / np.sqrt(n - 1), rtol=0.03)
    assert abs(np.mean(r)) < 0.005


def test_paired_bootstrap_signs():
    frame = pd.DataFrame({"a": np.arange(10.), "b": np.arange(10.) + 1})
    row = paired_bootstrap(frame, [("a", "b")], draws=200).iloc[0]
    assert row.delta_mll == -1 and row.ci_low == row.ci_high == -1
