import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.task6 import BANDS, burden_rows


def test_burden_rows_match_figure7_arithmetic():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.3, (5, 6, 21))
    z[0, 0, :3] = np.nan
    roster = pd.DataFrame({"subject_id": list("abcde")})
    total, banded = burden_rows(z, roster)
    assert len(total) == 5 and len(banded) == 15
    assert (total.n_total_abs_z_gt_2 == total.n_positive_z_gt_2 + total.n_negative_z_lt_minus_2).all()
    np.testing.assert_allclose(total.total_deviation_burden,
                               total.n_total_abs_z_gt_2 / total.n_valid_positions)
    assert total.n_valid_positions.iloc[0] == 6 * 21 - 3
    assert total.n_positive_z_gt_2.iloc[1] == (z[1] > 2).sum()
    outer = banded.query("depth_band == 'outer'")
    assert outer.depth_indices.unique().tolist() == ["0-6"]
    assert outer.n_negative_z_lt_minus_2.iloc[2] == (z[2][:, list(BANDS["outer"])] < -2).sum()
    # Band counts sum to the total.
    sums = banded.groupby("subject_id").n_valid_positions.sum()
    np.testing.assert_array_equal(sums.to_numpy(), total.n_valid_positions.to_numpy())


def test_custom_thresholds():
    z = np.array([[[2.5, -2.5, 1.9] * 7]], dtype=float)
    total, _ = burden_rows(z, pd.DataFrame({"subject_id": ["a"]}), -3., 1.8)
    assert total.n_positive_z_gt_2.item() == 14 and total.n_negative_z_lt_minus_2.item() == 0
