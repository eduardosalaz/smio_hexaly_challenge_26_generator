"""Customer demand sampling (SPEC §4.3).

Three flavors:
- ``uniform``: ``U(low, high)`` integers.
- ``bimodal``: 70/30 light/heavy mix per SPEC §4.3 (light ``U(1, 5)``,
  heavy ``U(20, 50)`` by default).
- ``cluster_proportional``: per-customer demand range scales with the
  customer's cluster size; only meaningful with ``clustered`` or
  ``mixed`` customer placement.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def sample_uniform_demands(
    rng: np.random.Generator, n: int, low: int, high: int
) -> npt.NDArray[np.int64]:
    if low < 1:
        raise ValueError(f"demand low must be >= 1 (SPEC §1.2); got {low}")
    if high < low:
        raise ValueError(f"demand high {high} must be >= low {low}")
    return rng.integers(low, high + 1, size=n, dtype=np.int64)


def sample_bimodal_demands(
    rng: np.random.Generator,
    n: int,
    light_low: int = 1,
    light_high: int = 5,
    heavy_low: int = 20,
    heavy_high: int = 50,
    light_pct: float = 0.7,
) -> npt.NDArray[np.int64]:
    """Mixture of two uniform integer distributions (SPEC §4.3 bimodal)."""
    if not 0.0 < light_pct < 1.0:
        raise ValueError(f"light_pct must be in (0, 1), got {light_pct}")
    if light_low < 1 or heavy_low < 1:
        raise ValueError("demand bounds must be >= 1 (SPEC §1.2)")
    if light_high < light_low or heavy_high < heavy_low:
        raise ValueError("each high must be >= corresponding low")

    is_light = rng.random(n) < light_pct
    light = rng.integers(light_low, light_high + 1, size=n, dtype=np.int64)
    heavy = rng.integers(heavy_low, heavy_high + 1, size=n, dtype=np.int64)
    return np.where(is_light, light, heavy).astype(np.int64)


def sample_cluster_proportional_demands(
    rng: np.random.Generator,
    cluster_assignments: npt.NDArray[np.int64],
    cluster_sizes: npt.NDArray[np.int64],
    base: int = 2,
    scale_per_cluster_member: float = 0.3,
) -> npt.NDArray[np.int64]:
    """Per-customer demand high-bound scales with the customer's cluster size.

    Customer ``i`` in cluster ``c`` (size ``S_c``) draws from
    ``U(base, base + ceil(scale_per_cluster_member * S_c))``. Customers
    with cluster id ``-1`` (the uniform half of ``mixed`` sampling) draw
    from ``U(base, base + 4)``.
    """
    if base < 1:
        raise ValueError(f"base must be >= 1, got {base}")
    n = len(cluster_assignments)
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        cid = int(cluster_assignments[i])
        if cid < 0:
            high = base + 4
        else:
            high = base + max(1, int(np.ceil(scale_per_cluster_member * cluster_sizes[cid])))
        out[i] = rng.integers(base, high + 1)
    return out
