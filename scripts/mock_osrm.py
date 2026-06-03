"""Haversine-based OSRM stand-in for FULL_MATRIX generation without Docker.

Implements the :class:`smio_clrp.osrm.OSRMClient` protocol structurally:
``table(coords)`` takes ``(N, 2)`` lon/lat coordinates and returns an
``(N, N)`` matrix of meters. Distances are:

    matrix[i, j] = haversine(i, j) * winding_factor * (1 + asymmetric_noise)

Not a substitute for real OSRM on the official 30-instance production
run — road networks produce nontrivial asymmetries and detours that
a simple scalar winding factor can't capture. This class is useful for:

- Pipeline validation at realistic scale without running Docker.
- Generating demo artifacts when a Geofabrik + OSRM setup is overkill.
- CI tests exercising the full ZMM -> matrix -> instance flow.

For the actual competition instances, use
:class:`smio_clrp.osrm.OSRMContainer` against a real OSRM server
following the README "Producing large-scale instances" section.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

_EARTH_RADIUS_M: float = 6_371_000.0
_DEFAULT_WINDING_FACTOR: float = 1.35
_DEFAULT_ASYMMETRY_PCT: float = 0.05


class HaversineMockOSRM:
    """Great-circle-based OSRM stand-in (see module docstring)."""

    def __init__(
        self,
        winding_factor: float = _DEFAULT_WINDING_FACTOR,
        asymmetry_pct: float = _DEFAULT_ASYMMETRY_PCT,
        seed: int = 42,
    ) -> None:
        if winding_factor < 1.0:
            raise ValueError(
                f"winding_factor must be >= 1.0 (road can't be shorter than "
                f"straight line); got {winding_factor}"
            )
        if not 0.0 <= asymmetry_pct < 1.0:
            raise ValueError(f"asymmetry_pct must be in [0, 1), got {asymmetry_pct}")
        self.winding_factor = winding_factor
        self.asymmetry_pct = asymmetry_pct
        self.seed = seed

    def table(self, coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"coords must be (N, 2), got shape {arr.shape}")
        n = arr.shape[0]

        lons = np.radians(arr[:, 0])
        lats = np.radians(arr[:, 1])

        # Pairwise haversine via broadcasting.
        dlon = lons[:, None] - lons[None, :]
        dlat = lats[:, None] - lats[None, :]
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(lats)[:, None] * np.cos(lats)[None, :] * np.sin(dlon / 2.0) ** 2
        )
        # Clip to [0, 1] — rounding can push a slightly above 1.0 for near-coincident points.
        c = 2.0 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))
        straight = _EARTH_RADIUS_M * c

        road = straight * self.winding_factor

        # Deterministic asymmetric perturbation.
        rng = np.random.default_rng(self.seed)
        perturb = 1.0 + rng.uniform(-self.asymmetry_pct, self.asymmetry_pct, size=(n, n))
        matrix = road * perturb
        np.fill_diagonal(matrix, 0.0)
        return matrix
