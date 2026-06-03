"""Unit tests for :mod:`smio_clrp.distances`.

Parity with :mod:`smio_clrp_verify` is enforced indirectly by the
end-to-end generator tests (generated instances + trivial solutions
pass the verifier, which recomputes distances with ``math.sqrt``).
"""

from __future__ import annotations

import math

import numpy as np

from smio_clrp.distances import euclidean_edge, route_distance


def test_euclidean_edge_zero_distance() -> None:
    assert euclidean_edge((0.0, 0.0), (0.0, 0.0)) == 0.0


def test_euclidean_edge_known_value() -> None:
    # 3-4-5 right triangle → exactly 5.0
    assert euclidean_edge((0.0, 0.0), (3.0, 4.0)) == 5.0


def test_euclidean_edge_rounds_to_one_decimal() -> None:
    # sqrt(2) ≈ 1.41421356...; rounded to 1 decimal → 1.4
    assert euclidean_edge((0.0, 0.0), (1.0, 1.0)) == 1.4


def test_euclidean_edge_matches_math_sqrt_rounded() -> None:
    p_a = (100.0, 100.0)
    p_b = (200.0, 300.0)
    expected = round(math.sqrt(100**2 + 200**2), 1)
    assert euclidean_edge(p_a, p_b) == expected


def test_route_distance_pairwise_rounding_before_sum() -> None:
    # Coords chosen so that each edge rounds to a clean 1-decimal value:
    #   (0,0) -> (3,4) = 5.0
    #   (3,4) -> (0,0) = 5.0
    # Route d -> c1 -> d: 5.0 + 5.0 = 10.0
    coords = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float64)
    assert route_distance(coords, [0, 1, 0]) == 10.0


def test_route_distance_accepts_ndarray_rows() -> None:
    coords = np.array(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
        dtype=np.float64,
    )
    # Square perimeter: 10 + 10 + 10 + 10 = 40
    assert route_distance(coords, [0, 1, 2, 3, 0]) == 40.0
