import numpy as np

from analysis_results.figure6_modeling.smoothing_bias import (
    EXCESS_VARIANCE, MODELS, mask_rings, r6_summary, ring_group,
)


def test_mask_rings_on_a_strip():
    # Triangulated strip of vertices 0..5; vertex 0 lies outside the mask.
    faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]])
    hops = mask_rings(faces, np.arange(1, 6), 6)
    assert list(hops) == [1, 1, 2, 2, 3]
    assert list(ring_group(hops)) == ["ring1", "ring1", "ring2", "ring2", "ring3plus"]


def test_mask_rings_without_outside_vertices_are_infinite():
    faces = np.array([[0, 1, 2]])
    assert np.isinf(mask_rings(faces, np.arange(3), 3)).all()


def test_r6_triggers_on_fraction_and_excess_variance():
    rng = np.random.default_rng(0)
    n = 2000
    small = rng.normal(0, 0.05, size=(len(MODELS), n))
    quiet = r6_summary({"outer": small})
    assert not quiet.r6_triggered.item()
    shifted = small.copy()
    shifted[MODELS["M01"], :40] = 0.8          # 2% of nodes exceed |0.5|
    assert r6_summary({"outer": shifted}).r6_triggered.item()
    wide = small.copy()
    wide[MODELS["M01"]] = rng.normal(0, np.sqrt(2 * EXCESS_VARIANCE), n)
    row = r6_summary({"outer": wide}).iloc[0]
    assert row.excess_var_M01_minus_M00 > EXCESS_VARIANCE and row.r6_triggered


def test_noise_reference_matches_iid_sampling_noise(tmp_path):
    from analysis_results.figure6_modeling.smoothing_bias import (
        BANDS, band_means, node_means, noise_reference,
    )
    rng = np.random.default_rng(3)
    nodes, n = 3000, 37
    shards = []
    for i in range(n):
        z = rng.normal(size=(2, nodes, 21))
        path = tmp_path / f"{i:02d}.npz"
        np.savez(path, z=z)
        shards.append(path)
    depth_mean, count, noise = node_means(shards, np.arange(nodes))
    assert count.min() == n
    zbar = band_means(depth_mean)
    table = noise_reference(zbar, noise).set_index(["band", "model"])
    # Independent depths: band-mean z has variance 1/7 (bands) or 1/21 (all), z-bar that / 37.
    for band, depths in BANDS.items():
        expected = 1 / (len(depths) * n)
        np.testing.assert_allclose(noise[band], expected, rtol=0.03)
        np.testing.assert_allclose(table.loc[(band, "M01"), "var_ratio_to_noise"], 1, atol=0.12)  # SE about 0.026
    assert table["expected_frac_abs_gt_0.5_iid_depth"].iloc[0] < 0.003
