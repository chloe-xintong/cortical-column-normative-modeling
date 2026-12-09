import numpy as np

from analysis_results.figure6_modeling.task4_nested import choose_bandwidth


def test_bandwidth_chosen_independently_and_ties_choose_zero():
    scores = np.array([[[2, 2, 3], [4, 1, 2]], [[1, 1, 2], [3, 2, 1]]], dtype=float)
    assert list(choose_bandwidth(scores)) == [0, 1]
