import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.fig7_r7 import burden_from_array, median_difference, select_examples


def frame():
    return pd.DataFrame({
        "subject_id": ["D3", "D1", "D2", "D4", "D5", "D6"],
        "diagnosis_at_scan": ["Normal", "Normal", "MCI", "AD", "AD", "Normal"],
        "global_cognition": [0.0, 0.0, 1.0, -2.0, -2.0, 2.0],
        "cohort_C": True, "cohort_G": True, "age_at_scan": 60.,
    })


def test_example_selection_ties_by_id():
    ex = select_examples(frame())
    assert ex.subject_id.iloc[1] == "D1"            # median 0.0 tie: D1 before D3
    assert ex.subject_id.iloc[3] == "D4"            # lowest AD tie: D4 before D5
    assert len(ex) == 4


def test_burden_from_array_counts_abs_gt_2():
    z = np.zeros((1, 2, 21))
    z[0, 0, :3] = 5
    z[0, 1, 5] = -3
    z[0, 1, 6] = np.nan
    np.testing.assert_allclose(burden_from_array(z, list(range(21))), [4 / 41])
    np.testing.assert_allclose(burden_from_array(z, list(range(3, 21))), [1 / 35])


def test_median_difference_direction():
    f = pd.DataFrame({"diagnosis_at_scan": ["Normal"] * 5 + ["MCI"] * 5 + ["AD"] * 5, "cohort_G": True,
                      "b": [0.01] * 5 + [0.03] * 5 + [0.05] * 5})
    md = median_difference(f, "b", np.random.default_rng(0)).set_index("contrast")
    assert np.isclose(md.loc["MCI-CN", "median_difference_pp"], 2.0)
    assert np.isclose(md.loc["AD-CN", "ci_low_pp"], 4.0)
