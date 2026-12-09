import numpy as np
from scipy.stats import t

from analysis_results.figure6_modeling.task2 import gaussian, summarize


def test_log_density_includes_original_scale_jacobian():
    x = np.column_stack((np.ones(8), np.arange(8) % 2))
    y = np.exp(np.linspace(-8, -7, 8))
    test = np.array([1, 1])
    target = 0.0006
    z, nll = gaussian(y, x, target, test, log=True)
    _, reference = gaussian(np.log(y), x, np.log(target), test)
    np.testing.assert_allclose(nll, reference + np.log(target))
    assert np.isfinite(z)
    assert np.isfinite(t.logpdf(z, len(y) - 2))


def test_paired_contrasts_use_common_positions(tmp_path):
    ids = np.array(["a", "b"])
    nll = np.broadcast_to([0., 1., 2., 3.], (2, 1, 21, 4)).copy()
    z = np.zeros_like(nll)
    nll[0, 0, 0, 1] = np.nan
    path = tmp_path / "shard.npz"
    np.savez(path, nll=nll, z=z, ids=ids, failures=1)
    assert summarize([path], ids, tmp_path) == 1
    import pandas as pd

    deltas = pd.read_csv(tmp_path / "delta_mll.csv")
    np.testing.assert_allclose(deltas.delta_mll, [1, 3, 2, -2])
    np.testing.assert_allclose(deltas.ci_high, deltas.delta_mll)
    assert pd.read_csv(tmp_path / "participant_mll.csv").n_common.tolist() == [20, 21]
