"""Synthetic spatial placement for COORDS instances (SPEC §4.3).

All samplers draw from the unit box ``[0, 1000]^2``. Customer samplers
return a :class:`CustomerSampling` carrying optional cluster metadata so
downstream samplers (depot / demand) can condition on it without
re-deriving cluster assignments.

Exported axes:
- Customer spatial: ``uniform``, ``clustered`` (Gaussian mixture),
  ``mixed`` (half clustered + half uniform).
- Depot positioning: ``random`` (uniform in box), ``grid`` (regular grid
  with mild jitter), ``peripheral`` (near boundary), ``co_located``
  (near customer cluster centers).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

UNIT_BOX_LOW: float = 0.0
UNIT_BOX_HIGH: float = 1000.0

_DEFAULT_CLUSTER_STD: float = 80.0
_DEFAULT_GRID_JITTER: float = 20.0
_DEFAULT_PERIPHERAL_DEPTH: float = 100.0
_DEFAULT_PERIPHERAL_MARGIN: float = 50.0
_DEFAULT_COLOCATED_SPREAD: float = 50.0


@dataclass(frozen=True)
class CustomerSampling:
    """Customer coordinates plus optional cluster metadata.

    ``cluster_*`` fields are populated for ``clustered`` and ``mixed``
    sampling. For ``mixed``, the uniform half has cluster assignment ``-1``
    and is not counted in ``cluster_sizes``.
    """

    coords: npt.NDArray[np.float64]
    cluster_centers: npt.NDArray[np.float64] | None = None
    cluster_assignments: npt.NDArray[np.int64] | None = None
    cluster_sizes: npt.NDArray[np.int64] | None = None


# ---------------------------------------------------------------------------
# Customer placement
# ---------------------------------------------------------------------------


def sample_uniform_points(rng: np.random.Generator, count: int) -> npt.NDArray[np.float64]:
    """Draw ``count`` (x, y) points uniformly from the SPEC §4.1 unit box."""
    return rng.uniform(UNIT_BOX_LOW, UNIT_BOX_HIGH, size=(count, 2))


def sample_clustered_points(
    rng: np.random.Generator,
    n: int,
    num_clusters: int,
    cluster_std: float = _DEFAULT_CLUSTER_STD,
) -> CustomerSampling:
    """Gaussian-mixture customer placement (SPEC §4.3 ``clustered``).

    ``num_clusters`` cluster centers are drawn uniformly from the unit
    box; each customer is assigned uniformly to a cluster and sampled
    from an isotropic normal around its center, then clamped to the box.
    """
    if not 1 <= num_clusters <= n:
        raise ValueError(f"num_clusters must be in [1, n], got num_clusters={num_clusters}, n={n}")
    centers = rng.uniform(UNIT_BOX_LOW, UNIT_BOX_HIGH, size=(num_clusters, 2))
    assignments = rng.integers(0, num_clusters, size=n).astype(np.int64)
    coords = centers[assignments] + rng.normal(0.0, cluster_std, size=(n, 2))
    np.clip(coords, UNIT_BOX_LOW, UNIT_BOX_HIGH, out=coords)
    sizes = np.bincount(assignments, minlength=num_clusters).astype(np.int64)
    return CustomerSampling(
        coords=coords,
        cluster_centers=centers,
        cluster_assignments=assignments,
        cluster_sizes=sizes,
    )


def sample_mixed_points(
    rng: np.random.Generator,
    n: int,
    num_clusters: int,
    cluster_fraction: float = 0.5,
    cluster_std: float = _DEFAULT_CLUSTER_STD,
) -> CustomerSampling:
    """Half clustered, half uniform (SPEC §4.3 ``mixed``).

    The clustered half occupies indices ``[0, n_clustered)``; the uniform
    half ``[n_clustered, n)``. Determinism: cluster centers, then
    clustered assignments+coords, then uniform coords (single rng).
    """
    if not 0 < cluster_fraction < 1:
        raise ValueError(f"cluster_fraction must be in (0, 1), got {cluster_fraction}")
    if not 1 <= num_clusters <= n:
        raise ValueError(f"num_clusters must be in [1, n], got num_clusters={num_clusters}, n={n}")
    n_clustered = max(1, round(n * cluster_fraction))
    n_uniform = n - n_clustered

    centers = rng.uniform(UNIT_BOX_LOW, UNIT_BOX_HIGH, size=(num_clusters, 2))
    cluster_assignments = rng.integers(0, num_clusters, size=n_clustered).astype(np.int64)
    cluster_coords = centers[cluster_assignments] + rng.normal(
        0.0, cluster_std, size=(n_clustered, 2)
    )
    np.clip(cluster_coords, UNIT_BOX_LOW, UNIT_BOX_HIGH, out=cluster_coords)
    uniform_coords = rng.uniform(UNIT_BOX_LOW, UNIT_BOX_HIGH, size=(n_uniform, 2))

    coords = np.vstack([cluster_coords, uniform_coords])
    assignments = np.concatenate([cluster_assignments, np.full(n_uniform, -1, dtype=np.int64)])
    sizes = np.bincount(cluster_assignments, minlength=num_clusters).astype(np.int64)
    return CustomerSampling(
        coords=coords,
        cluster_centers=centers,
        cluster_assignments=assignments,
        cluster_sizes=sizes,
    )


# ---------------------------------------------------------------------------
# Depot placement
# ---------------------------------------------------------------------------


def sample_grid_depots(
    rng: np.random.Generator, m: int, jitter: float = _DEFAULT_GRID_JITTER
) -> npt.NDArray[np.float64]:
    """Regular grid with mild per-depot jitter.

    Mild jitter avoids artifacts of perfect grid alignment (e.g., ties
    in the screen's nearest-depot assignment) while keeping the
    balanced-coverage property that lets tight rho instances pass the
    screen under uniform customer placement.
    """
    cols = int(np.ceil(np.sqrt(m)))
    rows = int(np.ceil(m / cols))
    extent = UNIT_BOX_HIGH - UNIT_BOX_LOW
    spacing_x = extent / (cols + 1)
    spacing_y = extent / (rows + 1)

    points = np.zeros((m, 2), dtype=np.float64)
    placed = 0
    for r in range(rows):
        for c in range(cols):
            if placed >= m:
                break
            x = UNIT_BOX_LOW + (c + 1) * spacing_x + rng.uniform(-jitter, jitter)
            y = UNIT_BOX_LOW + (r + 1) * spacing_y + rng.uniform(-jitter, jitter)
            points[placed] = [x, y]
            placed += 1
    np.clip(points, UNIT_BOX_LOW, UNIT_BOX_HIGH, out=points)
    return points


def sample_peripheral_depots(
    rng: np.random.Generator,
    m: int,
    depth: float = _DEFAULT_PERIPHERAL_DEPTH,
    margin: float = _DEFAULT_PERIPHERAL_MARGIN,
) -> npt.NDArray[np.float64]:
    """Sample near the boundary of the unit box.

    Each depot lands within ``depth`` of one of the four sides. Offsets
    along the side are kept ``margin`` away from corners.
    """
    extent = UNIT_BOX_HIGH - UNIT_BOX_LOW
    sides = rng.integers(0, 4, size=m)
    points = np.zeros((m, 2), dtype=np.float64)
    for k in range(m):
        side = int(sides[k])
        t = float(rng.uniform(margin, extent - margin))
        d = float(rng.uniform(0.0, depth))
        if side == 0:  # bottom
            x, y = t, UNIT_BOX_LOW + d
        elif side == 1:  # right
            x, y = UNIT_BOX_HIGH - d, t
        elif side == 2:  # top
            x, y = t, UNIT_BOX_HIGH - d
        else:  # left
            x, y = UNIT_BOX_LOW + d, t
        points[k] = [x, y]
    return points


def sample_cluster_colocated_depots(
    rng: np.random.Generator,
    m: int,
    cluster_centers: npt.NDArray[np.float64],
    spread: float = _DEFAULT_COLOCATED_SPREAD,
) -> npt.NDArray[np.float64]:
    """Place depots near customer cluster centers (round-robin if m > k).

    Caller supplies ``cluster_centers`` from a clustered/mixed customer
    sample; this depot strategy is meaningless without it.
    """
    if cluster_centers is None or len(cluster_centers) == 0:
        raise ValueError("co_located depots require non-empty cluster_centers")
    k = len(cluster_centers)
    points = np.zeros((m, 2), dtype=np.float64)
    for i in range(m):
        center = cluster_centers[i % k]
        x = float(center[0] + rng.normal(0.0, spread))
        y = float(center[1] + rng.normal(0.0, spread))
        points[i, 0] = max(UNIT_BOX_LOW, min(UNIT_BOX_HIGH, x))
        points[i, 1] = max(UNIT_BOX_LOW, min(UNIT_BOX_HIGH, y))
    return points
