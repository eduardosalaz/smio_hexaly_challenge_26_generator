"""Tests for SPEC §4.3 axis samplers (spatial, demand) added in milestone 8."""

from __future__ import annotations

import numpy as np
import pytest

from smio_clrp.demands import (
    sample_bimodal_demands,
    sample_cluster_proportional_demands,
)
from smio_clrp.spatial import (
    UNIT_BOX_HIGH,
    UNIT_BOX_LOW,
    sample_cluster_colocated_depots,
    sample_clustered_points,
    sample_grid_depots,
    sample_mixed_points,
    sample_peripheral_depots,
)

# ---------------------------------------------------------------------------
# Customer spatial axes
# ---------------------------------------------------------------------------


def test_clustered_points_in_box_and_cluster_metadata() -> None:
    rng = np.random.default_rng(0)
    sample = sample_clustered_points(rng, n=100, num_clusters=5)
    assert sample.coords.shape == (100, 2)
    assert sample.cluster_centers is not None
    assert sample.cluster_centers.shape == (5, 2)
    assert sample.cluster_assignments is not None
    assert sample.cluster_assignments.shape == (100,)
    assert sample.cluster_sizes is not None
    assert int(sample.cluster_sizes.sum()) == 100
    assert (sample.coords >= UNIT_BOX_LOW).all()
    assert (sample.coords <= UNIT_BOX_HIGH).all()


def test_clustered_points_are_deterministic() -> None:
    a = sample_clustered_points(np.random.default_rng(7), 50, 4)
    b = sample_clustered_points(np.random.default_rng(7), 50, 4)
    assert np.array_equal(a.coords, b.coords)
    assert np.array_equal(a.cluster_assignments, b.cluster_assignments)


def test_clustered_points_reject_bad_num_clusters() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="num_clusters"):
        sample_clustered_points(rng, n=10, num_clusters=0)
    with pytest.raises(ValueError, match="num_clusters"):
        sample_clustered_points(rng, n=10, num_clusters=20)


def test_mixed_points_split_between_clustered_and_uniform() -> None:
    rng = np.random.default_rng(3)
    sample = sample_mixed_points(rng, n=100, num_clusters=4, cluster_fraction=0.6)
    assert sample.coords.shape == (100, 2)
    assert sample.cluster_assignments is not None
    # First 60 are clustered (valid indices 0..3); remaining 40 have -1.
    n_clustered = round(100 * 0.6)
    assert (sample.cluster_assignments[:n_clustered] >= 0).all()
    assert (sample.cluster_assignments[n_clustered:] == -1).all()
    assert sample.cluster_sizes is not None
    assert int(sample.cluster_sizes.sum()) == n_clustered


# ---------------------------------------------------------------------------
# Depot positioning axes
# ---------------------------------------------------------------------------


def test_grid_depots_cover_unit_box() -> None:
    rng = np.random.default_rng(0)
    depots = sample_grid_depots(rng, m=9)
    assert depots.shape == (9, 2)
    assert (depots >= UNIT_BOX_LOW).all()
    assert (depots <= UNIT_BOX_HIGH).all()
    # Grid spread should cover >50% of each axis for m=9.
    assert depots[:, 0].max() - depots[:, 0].min() > 500
    assert depots[:, 1].max() - depots[:, 1].min() > 500


def test_grid_depots_are_deterministic() -> None:
    a = sample_grid_depots(np.random.default_rng(11), m=7)
    b = sample_grid_depots(np.random.default_rng(11), m=7)
    assert np.array_equal(a, b)


def test_peripheral_depots_near_boundary() -> None:
    rng = np.random.default_rng(0)
    depots = sample_peripheral_depots(rng, m=20, depth=100.0)
    assert depots.shape == (20, 2)
    # Each depot must be within ``depth`` of at least one side.
    for d in depots:
        min_dist_to_side = min(
            d[0] - UNIT_BOX_LOW,
            UNIT_BOX_HIGH - d[0],
            d[1] - UNIT_BOX_LOW,
            UNIT_BOX_HIGH - d[1],
        )
        assert min_dist_to_side <= 100.0


def test_cluster_colocated_depots_stay_near_cluster_centers() -> None:
    rng = np.random.default_rng(0)
    centers = np.array([[200.0, 200.0], [800.0, 800.0]], dtype=np.float64)
    depots = sample_cluster_colocated_depots(rng, m=4, cluster_centers=centers, spread=30.0)
    assert depots.shape == (4, 2)
    # Each depot should be close to one of the two centers.
    for d in depots:
        dists = np.linalg.norm(centers - d, axis=1)
        assert dists.min() < 150.0, f"depot {d} not near any cluster center"


def test_cluster_colocated_depots_reject_empty_centers() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="cluster_centers"):
        sample_cluster_colocated_depots(
            rng, m=3, cluster_centers=np.zeros((0, 2), dtype=np.float64)
        )


# ---------------------------------------------------------------------------
# Demand axes
# ---------------------------------------------------------------------------


def test_bimodal_demands_hit_both_ranges() -> None:
    rng = np.random.default_rng(0)
    demands = sample_bimodal_demands(
        rng, n=1000, light_low=1, light_high=5, heavy_low=20, heavy_high=50, light_pct=0.7
    )
    light = demands[demands <= 5]
    heavy = demands[demands >= 20]
    middle = demands[(demands > 5) & (demands < 20)]
    assert middle.size == 0, "bimodal should produce no middle-range values"
    # Rough 70/30 split; allow some variance.
    assert 0.6 < len(light) / 1000 < 0.8
    assert 0.2 < len(heavy) / 1000 < 0.4


def test_bimodal_demands_reject_invalid_pct() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="light_pct"):
        sample_bimodal_demands(rng, n=10, light_pct=1.0)
    with pytest.raises(ValueError, match="light_pct"):
        sample_bimodal_demands(rng, n=10, light_pct=0.0)


def test_cluster_proportional_demands_scale_with_cluster_size() -> None:
    # 5 customers: 4 in a big cluster (id 0, size 4), 1 in a small cluster (id 1, size 1).
    assignments = np.array([0, 0, 0, 0, 1], dtype=np.int64)
    sizes = np.array([4, 1], dtype=np.int64)
    # Run many trials to assess stochastic scaling.
    big_totals = []
    small_totals = []
    for seed in range(50):
        r = np.random.default_rng(seed)
        dem = sample_cluster_proportional_demands(r, assignments, sizes)
        big_totals.append(int(dem[:4].sum()) / 4.0)
        small_totals.append(int(dem[4]))
    # Big-cluster customers should have higher mean demand than small-cluster.
    assert np.mean(big_totals) > np.mean(small_totals)


def test_cluster_proportional_demands_handle_uniform_half() -> None:
    # ``mixed`` sampling uses -1 for the uniform half; those customers get
    # a fixed base range.
    rng = np.random.default_rng(0)
    assignments = np.array([-1, -1, -1], dtype=np.int64)
    sizes = np.array([0], dtype=np.int64)
    demands = sample_cluster_proportional_demands(rng, assignments, sizes, base=2)
    assert demands.shape == (3,)
    assert (demands >= 2).all()
