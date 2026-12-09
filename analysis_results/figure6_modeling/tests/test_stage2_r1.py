import pandas as pd

from analysis_results.figure6_modeling.stage2_r1 import select_family


def test_preregistered_r1_requires_both_tails_and_strict_ci():
    intervals = pd.DataFrame({"contrast": ["D-B", "A-C"], "ci_high": [0.009, 1.]})
    calibration = pd.DataFrame({
        "model": ["D", "D"], "band": ["all", "outer"],
        "upper_tail_2": [0.035, 0.09], "lower_tail_2": [0.015, 0.0],
    })
    assert select_family(intervals, calibration) == "D"
    intervals.loc[0, "ci_high"] = 0.01
    assert select_family(intervals, calibration) == "B"
    intervals.loc[0, "ci_high"] = 0.009
    calibration.loc[0, "lower_tail_2"] = 0.014
    assert select_family(intervals, calibration) == "B"
