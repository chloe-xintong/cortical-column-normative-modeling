import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.task4_ablation import contrasts


def test_contrast_is_with_minus_without():
    data = pd.DataFrame({"subject_id": ["one", "two"], "model": ["M01"] * 2,
                         "band": ["outer"] * 2, "with_thickness": [4., 6.],
                         "without_thickness": [5., 7.]})
    row = contrasts(data).iloc[0]
    np.testing.assert_allclose([row.delta_mll_with_minus_without, row.ci_low, row.ci_high], -1.)
