"""Depot capacity, vehicle count, and opening-cost sampling.

Capacities are sampled to hit target rho values (SPEC §4.2), where::

    rho_depot   = sum(q_j) / sum(W_i)
    rho_vehicle = sum(q_j) / (Q * sum(V_i))

Given a target rho and the demand sum, we compute the required total
capacity, split it evenly across depots with mild multiplicative jitter,
round to integers, then top up any rounding shortfall with deterministic
RNG-driven additions so the final sum equals the target exactly.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

_DEFAULT_JITTER: float = 0.1


def _distribute_to_target(
    rng: np.random.Generator, m: int, total_target: int, jitter: float
) -> npt.NDArray[np.int64]:
    base = total_target / m
    factors = rng.uniform(1.0 - jitter, 1.0 + jitter, size=m)
    values = np.maximum(np.rint(base * factors).astype(np.int64), 1)
    shortfall = total_target - int(values.sum())
    if shortfall > 0:
        adds = rng.integers(0, m, size=shortfall)
        for idx in adds:
            values[idx] += 1
    elif shortfall < 0:
        excess = -shortfall
        # Subtract from depots that have slack above 1 to preserve the V_i >= 1
        # invariant. Deterministic traversal.
        while excess > 0:
            idx = int(rng.integers(0, m))
            if values[idx] > 1:
                values[idx] -= 1
                excess -= 1
    return values


def sample_depot_capacities(
    rng: np.random.Generator,
    m: int,
    demand_sum: int,
    rho_depot_target: float,
    jitter: float = _DEFAULT_JITTER,
) -> npt.NDArray[np.int64]:
    if not 0 < rho_depot_target <= 1:
        raise ValueError(f"rho_depot_target must be in (0, 1], got {rho_depot_target}")
    total_target = math.ceil(demand_sum / rho_depot_target)
    return _distribute_to_target(rng, m, total_target, jitter)


def sample_depot_max_vehicles(
    rng: np.random.Generator,
    m: int,
    demand_sum: int,
    vehicle_capacity: int,
    rho_vehicle_target: float,
    jitter: float = _DEFAULT_JITTER,
) -> npt.NDArray[np.int64]:
    if not 0 < rho_vehicle_target <= 1:
        raise ValueError(f"rho_vehicle_target must be in (0, 1], got {rho_vehicle_target}")
    if vehicle_capacity <= 0:
        raise ValueError(f"vehicle_capacity must be positive, got {vehicle_capacity}")
    total_target = math.ceil(demand_sum / (vehicle_capacity * rho_vehicle_target))
    return _distribute_to_target(rng, m, total_target, jitter)


def sample_load_balanced_depot_capacities(
    per_depot_demand: npt.NDArray[np.int64],
    rho_depot_target: float,
) -> npt.NDArray[np.int64]:
    """W_i proportional to a depot's expected nearest-depot load.

    ``W_i = max(1, ceil(per_depot_demand_i / rho_depot_target))``. The
    integer ceiling provides sub-unit per-depot slack; the aggregate
    ``sum(W_i)`` stays within ``m/2`` units of ``sum(demand) / rho_depot_target``
    so rho remains a meaningful description of capacity tightness.

    Pure function of inputs — no RNG. Used for tight / asymmetric rho
    entries where uniform W sampling can't survive the screen's
    nearest-depot assignment under geographic concentration.
    """
    if not 0 < rho_depot_target <= 1:
        raise ValueError(f"rho_depot_target must be in (0, 1], got {rho_depot_target}")
    base = per_depot_demand.astype(np.float64) / rho_depot_target
    return np.maximum(np.ceil(base).astype(np.int64), 1)


def sample_load_balanced_depot_max_vehicles(
    per_depot_demand: npt.NDArray[np.int64],
    vehicle_capacity: int,
    rho_vehicle_target: float,
) -> npt.NDArray[np.int64]:
    """V_i sized so the screen's per-depot FFD pack fits.

    ``V_i = max(1, ceil(per_depot_demand_i / Q / rho_vehicle_target))``.
    Gives roughly ``1/rho_v`` headroom over the theoretical-minimum
    route count (``ceil(demand_i / Q)``), absorbing FFD's ~5-15%
    packing waste comfortably for ``rho_v`` up to ~0.90.

    Pure function of inputs — no RNG.
    """
    if not 0 < rho_vehicle_target <= 1:
        raise ValueError(f"rho_vehicle_target must be in (0, 1], got {rho_vehicle_target}")
    if vehicle_capacity <= 0:
        raise ValueError(f"vehicle_capacity must be positive, got {vehicle_capacity}")
    base = per_depot_demand.astype(np.float64) / vehicle_capacity / rho_vehicle_target
    return np.maximum(np.ceil(base).astype(np.int64), 1)


def sample_opening_costs(
    rng: np.random.Generator, m: int, low: float, high: float
) -> npt.NDArray[np.float64]:
    if low < 0 or high < low:
        raise ValueError(f"invalid opening_cost range [{low}, {high}]")
    return rng.uniform(low, high, size=m)
