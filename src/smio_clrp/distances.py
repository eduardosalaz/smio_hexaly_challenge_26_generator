"""Euclidean distance primitives for COORDS instances.

SPEC §1.5 / §3.3 normative rule: edge cost is ``round(sqrt(dx**2 + dy**2), 1)``
and route cost is the sum of rounded edge costs (pairwise rounding, *before*
summation).

Uses :func:`math.sqrt` rather than :func:`numpy.sqrt` so this module produces
bit-identical distances with :mod:`smio_clrp_verify`, which is stdlib-only.
Any future change here must keep that equivalence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import numpy.typing as npt


def euclidean_edge(
    p_a: Sequence[float] | npt.NDArray[np.float64],
    p_b: Sequence[float] | npt.NDArray[np.float64],
) -> float:
    dx = float(p_a[0]) - float(p_b[0])
    dy = float(p_a[1]) - float(p_b[1])
    return round(math.sqrt(dx * dx + dy * dy), 1)


def route_distance(coords: npt.NDArray[np.float64], node_indices: Sequence[int]) -> float:
    """Pairwise-rounded Euclidean distance along a 0-based node path."""
    total = 0.0
    for a, b in pairwise(node_indices):
        total += euclidean_edge(coords[a], coords[b])
    return total
