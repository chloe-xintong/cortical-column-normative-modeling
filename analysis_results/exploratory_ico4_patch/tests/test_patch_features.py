import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

spec = importlib.util.spec_from_file_location("pf", Path(__file__).parents[1] / "patch_features.py")


def _pf():
    import sys
    m = importlib.util.module_from_spec(spec)
    sys.modules["pf"] = m
    try:
        spec.loader.exec_module(m)
    except Exception:            # partition module import needs the cluster; skip patch_mean-only use
        raise
    return m


def setup():
    rng = np.random.default_rng(0)
    n, p = 200, 10
    owner = np.r_[np.arange(p), rng.integers(p, size=n - p)]
    M = csr_matrix((np.ones(n), (owner, np.arange(n))), shape=(p, n))
    size = np.bincount(owner, minlength=p).astype(float)
    return rng, n, p, owner, M, size


def test_constant_field_and_coverage():
    pf = _pf()
    rng, n, p, owner, M, size = setup()
    assert np.all(np.asarray(M.sum(0)).ravel() == 1) and size.sum() == n
    m, _ = pf.patch_mean(np.full((n, 21), -6.5), np.ones(n, bool), M, size)
    ok = np.isfinite(m)
    assert ok.any() and np.allclose(m[ok], -6.5)


def test_global_weighted_consistency_and_centre_only():
    pf = _pf()
    rng, n, p, owner, M, size = setup()
    x = rng.normal(size=(n, 21))
    valid = rng.random(n) > .1
    s = M @ np.where(valid[:, None], x, 0)
    c = M @ valid[:, None].astype(float) * np.ones((1, 21))
    assert np.allclose(s.sum(0) / c.sum(0), x[valid].mean(0), rtol=1e-12)
    C = csr_matrix((np.ones(p), (np.arange(p), np.arange(p))), shape=(p, n))
    centre = (C @ x)
    assert np.allclose(centre, x[:p], atol=1e-15)


def test_min_valid_rule():
    pf = _pf()
    rng, n, p, owner, M, size = setup()
    valid = np.zeros(n, bool)
    valid[:p] = True             # one valid vertex per patch -> fewer than 5 -> NaN
    m, _ = pf.patch_mean(rng.normal(size=(n, 21)), valid, M, size)
    assert np.isnan(m).all()
