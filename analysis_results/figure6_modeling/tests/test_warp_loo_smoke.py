import numpy as np
from scipy.stats import norm, t

from analysis_results.figure6_modeling.warp_loo_smoke import closed_loo


def test_fixed_transform_closed_loo_matches_deleted_refits():
    rng = np.random.default_rng(156)
    x = np.column_stack((np.ones(24), np.arange(24) % 2, rng.normal(size=(24, 2))))
    warped = np.arcsinh(rng.lognormal(size=len(x)))
    actual = closed_loo(warped, x)
    expected = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        design, y = x[keep], warped[keep]
        inverse = np.linalg.pinv(design)
        beta = inverse @ y
        df = len(y) - design.shape[1]
        scale = np.linalg.norm(y - design @ beta) / np.sqrt(df)
        scale *= np.sqrt(1 + np.linalg.norm(x[i] @ inverse) ** 2)
        expected.append(norm.ppf(t.cdf((warped[i] - x[i] @ beta) / scale, df)))
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
