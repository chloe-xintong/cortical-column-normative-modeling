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


def test_r7_fixed_bandwidth_overrides_choice_but_keeps_inner_record():
    from scipy.sparse import eye
    from analysis_results.figure6_modeling.task6 import z_unit
    rng = np.random.default_rng(4)
    n_cn, n_other, nodes = 40, 3, 3
    cn = np.r_[np.ones(n_cn, bool), np.zeros(n_other, bool)]
    folds = np.r_[np.arange(n_cn) % 5, -np.ones(n_other, int)]
    x = np.stack(np.broadcast_arrays(np.ones((len(cn), 1)), rng.normal(size=(len(cn), 1)),
                                     (np.arange(len(cn)) % 2)[:, None], rng.uniform(2, 3, (len(cn), nodes))),
                 axis=-1).astype(float)
    y = np.exp(-7 + 0.05 * rng.normal(size=(len(cn), nodes, 21)))
    data = {"cn": cn, "folds": folds, "y": y, "x_z": x}
    weights = {5.: eye(nodes, format="csr"), 3.: eye(nodes, format="csr")}
    rows, z, b, inner, n_train = z_unit(5, data, weights, (0., 5.), {5: 5.0, 6: 3.0})
    assert b == 5.0 and n_train == n_cn and list(rows) == list(range(n_cn, n_cn + n_other))
    assert inner.shape == (2,) and z.shape == (n_other, nodes, 21)
    rows6, _, b6, _, _ = z_unit(6, data, weights, (0., 5.), {5: 5.0, 6: 3.0})
    assert b6 == 3.0 and list(rows6) == list(rows)
    rows0, _, _, _, n0 = z_unit(0, data, weights, (0., 5.), {5: 5.0, 6: 3.0})
    assert set(rows0) == set(np.flatnonzero(cn & (folds == 0))) and n0 == 32
