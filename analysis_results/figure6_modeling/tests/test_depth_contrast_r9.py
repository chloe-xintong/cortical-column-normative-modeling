import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import depth_contrast_r9 as r9


def test_delta_zero_reproduces_profiles():
    rng = np.random.default_rng(0)
    p = rng.uniform(.5, 1.5, (3, 4, 21))
    p[0, 0, 5] = np.nan
    out = r9.shift_profiles(p, rng.uniform(1, 4, (3, 4)), 0.0)
    ok = np.isfinite(p)
    assert np.array_equal(np.isfinite(out[1:]), ok[1:])
    assert np.max(np.abs(out[ok] - p[ok]) / p[ok]) < 1e-12


def test_linear_profile_maps_exactly():
    f = np.linspace(0, 1, 21)
    p = (2 + 3 * f)[None, :]
    length = np.array([2.5])
    d = 0.25 / 2.5
    out = r9.shift_profiles(p, length)
    assert np.allclose(out, 2 + 3 * (d + f * (1 - 2 * d)))
    assert np.isclose(out[0, 0], 2 + 3 * d) and np.isclose(out[0, -1], 2 + 3 * (1 - d))


def test_bands_and_contrast():
    p = np.arange(21, dtype=float)[None]
    o, i, r = r9.contrast(p)
    assert o[0] == 5.5 and i[0] == 14.5 and r[0] == 10


def test_bootstrap_beta_recovers_slope():
    rng = np.random.default_rng(1)
    n = 300
    f = pd.DataFrame({"subject_id": [str(i) for i in range(n)], "age": rng.uniform(30, 80, n),
                      "sex": rng.integers(1, 3, n), "thickness": rng.normal(2.5, .1, n), "group": "x"})
    f["age_decade"] = f.age / 10
    f["R"] = rng.normal(0, 1, n)
    f["C"] = 0.2 * f.age_decade + 0.5 * f.R + rng.normal(0, .1, n)
    fr = {"original": f, "shifted": f.assign(C=f.C + .01 * f.age_decade)}
    point, _ = r9.fit_all(fr)
    b = point.set_index(["model", "boundary"]).beta
    assert abs(b["B", "original"] - .2) < .02
    assert abs(b["B", "shifted"] - b["B", "original"] - .01) < 1e-9
    boot = r9.bootstrap(fr, 200, 3)
    comp = r9.comparisons(point, boot).set_index("comparison")
    assert abs(comp.loc["delta_beta B (shifted - original)", "estimate"] - .01) < 1e-9


def test_a1_shifted_bands():
    p = np.arange(21, dtype=float)[None]
    o, i, r = r9.contrast(p, r9.OUTER_SHIFT, r9.INNER_SHIFT)
    assert o[0] == 6.5 and i[0] == 13.5 and r[0] == 10
