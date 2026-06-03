"""Top-level synthetic CLRP instance generator.

For COORDS instances (small + medium scales, SPEC §4.1) the generator
dispatches on three axes — customer spatial distribution, depot
positioning, demand distribution — described in SPEC §4.3. FULL_MATRIX
(large) instances are produced by :func:`smio_clrp.zmm.generate_zmm_instance`;
the CLI selects between the two based on ``InstanceConfig.distance_format``.

Determinism is in ``(config, generator_version)``. Sampling order inside
:func:`generate_instance` (and in ZMM) is the contract:
customer coords → depot coords → demands → depot capacities →
depot max vehicles → opening costs. Reordering is a breaking change
that bumps ``generator_version`` (SPEC §5.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .capacities import (
    sample_depot_capacities,
    sample_depot_max_vehicles,
    sample_load_balanced_depot_capacities,
    sample_load_balanced_depot_max_vehicles,
    sample_opening_costs,
)
from .demands import (
    sample_bimodal_demands,
    sample_cluster_proportional_demands,
    sample_uniform_demands,
)
from .instance import Customer, Depot, DistanceFormat, Instance
from .screen import ScreenRejection, run_screen
from .spatial import (
    CustomerSampling,
    sample_cluster_colocated_depots,
    sample_clustered_points,
    sample_grid_depots,
    sample_mixed_points,
    sample_peripheral_depots,
    sample_uniform_points,
)


@dataclass(frozen=True)
class InstanceConfig:
    name: str
    n: int
    m: int
    vehicle_capacity: int
    route_fixed_cost: float
    rho_depot_target: float
    rho_vehicle_target: float
    demand_low: int
    demand_high: int
    opening_cost_low: float
    opening_cost_high: float
    seed: int
    # SPEC §4.3 axis selectors. Defaults preserve backward compatibility
    # with milestone 4 sample configs.
    spatial: str = "uniform"
    depot_positioning: str = "random"
    demand: str = "uniform"
    num_clusters: int = 5
    # Bimodal demand parameters (SPEC §4.3 default split is 70/30).
    bimodal_light_pct: float = 0.7
    bimodal_light_low: int = 1
    bimodal_light_high: int = 5
    bimodal_heavy_low: int = 20
    bimodal_heavy_high: int = 50
    # FULL_MATRIX (ZMM) routing — used by the CLI to dispatch to
    # smio_clrp.zmm.generate_zmm_instance. None for COORDS configs.
    distance_format: str = "COORDS"
    polygons_path: str | None = None
    osm_extract: str | None = None
    # When True, W_i and V_i are sampled proportional to each depot's
    # expected nearest-depot load (with small extra slack), instead of
    # uniformly across depots. Required for tight/asymmetric rho entries
    # so that the screen's nearest-depot + FFD pipeline can fit. The
    # global capacity sum still ~ demand / rho, so rho stays meaningful.
    capacity_load_balanced: bool = False


def generate_instance(
    config: InstanceConfig,
    generator_version: str,
    *,
    run_screen_check: bool = True,
) -> Instance:
    """Generate a synthetic COORDS instance from an :class:`InstanceConfig`.

    For ``FULL_MATRIX`` configs use
    :func:`smio_clrp.zmm.generate_zmm_instance` instead — this function
    only handles the synthetic small/medium pipeline.
    """
    if config.distance_format != "COORDS":
        raise ValueError(
            f"generate_instance only handles COORDS configs; got "
            f"distance_format={config.distance_format!r}. Use "
            f"smio_clrp.zmm.generate_zmm_instance for FULL_MATRIX."
        )
    rng = np.random.default_rng(config.seed)

    customer_sampling = _sample_customer_coords(rng, config)
    depot_coords = _sample_depot_coords(rng, config, customer_sampling)
    demands = _sample_demands(rng, config, customer_sampling)

    demand_sum = int(demands.sum())
    if config.capacity_load_balanced:
        per_depot_demand = _nearest_depot_load(customer_sampling.coords, depot_coords, demands)
        depot_capacities = sample_load_balanced_depot_capacities(
            per_depot_demand, config.rho_depot_target
        )
        depot_max_vehicles = sample_load_balanced_depot_max_vehicles(
            per_depot_demand, config.vehicle_capacity, config.rho_vehicle_target
        )
    else:
        depot_capacities = sample_depot_capacities(
            rng, config.m, demand_sum, config.rho_depot_target
        )
        depot_max_vehicles = sample_depot_max_vehicles(
            rng, config.m, demand_sum, config.vehicle_capacity, config.rho_vehicle_target
        )
    opening_costs = sample_opening_costs(
        rng, config.m, config.opening_cost_low, config.opening_cost_high
    )
    # Snap to the 2-decimal precision the writer emits, so the in-memory
    # Instance equals its serialized form (no cost drift on file re-read).
    opening_costs = np.array([float(f"{v:.2f}") for v in opening_costs], dtype=np.float64)

    depots = tuple(
        Depot(
            id=i + 1,
            x=float(depot_coords[i, 0]),
            y=float(depot_coords[i, 1]),
            opening_cost=float(opening_costs[i]),
            capacity=int(depot_capacities[i]),
            max_vehicles=int(depot_max_vehicles[i]),
        )
        for i in range(config.m)
    )
    customers = tuple(
        Customer(
            id=config.m + j + 1,
            x=float(customer_sampling.coords[j, 0]),
            y=float(customer_sampling.coords[j, 1]),
            demand=int(demands[j]),
        )
        for j in range(config.n)
    )

    instance = Instance(
        name=config.name,
        depots=depots,
        customers=customers,
        vehicle_capacity=config.vehicle_capacity,
        route_fixed_cost=config.route_fixed_cost,
        distance_format=DistanceFormat.COORDS,
        seed=config.seed,
        generator_version=generator_version,
    )

    if run_screen_check:
        result = run_screen(instance)
        if not result.passed:
            raise ScreenRejection(result, config.name)

    return instance


# ---------------------------------------------------------------------------
# Axis dispatch
# ---------------------------------------------------------------------------


def _sample_customer_coords(rng: np.random.Generator, config: InstanceConfig) -> CustomerSampling:
    if config.spatial == "uniform":
        return CustomerSampling(coords=sample_uniform_points(rng, config.n))
    if config.spatial == "clustered":
        return sample_clustered_points(rng, config.n, config.num_clusters)
    if config.spatial == "mixed":
        return sample_mixed_points(rng, config.n, config.num_clusters)
    raise ValueError(f"unknown spatial axis: {config.spatial!r}")


def _sample_depot_coords(
    rng: np.random.Generator,
    config: InstanceConfig,
    customer_sampling: CustomerSampling,
) -> npt.NDArray[np.float64]:
    if config.depot_positioning == "random":
        return sample_uniform_points(rng, config.m)
    if config.depot_positioning == "grid":
        return sample_grid_depots(rng, config.m)
    if config.depot_positioning == "peripheral":
        return sample_peripheral_depots(rng, config.m)
    if config.depot_positioning == "co_located":
        if customer_sampling.cluster_centers is None:
            raise ValueError("co_located depot positioning requires clustered or mixed customers")
        return sample_cluster_colocated_depots(rng, config.m, customer_sampling.cluster_centers)
    raise ValueError(f"unknown depot_positioning axis: {config.depot_positioning!r}")


def _nearest_depot_load(
    customer_coords: npt.NDArray[np.float64],
    depot_coords: npt.NDArray[np.float64],
    demands: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Per-depot total demand under Euclidean nearest-depot assignment.

    Mirrors the screen's tie-breaking (lowest depot index wins on ties)
    so the load distribution this returns is exactly what the screen
    will see when it runs.
    """
    m = depot_coords.shape[0]
    per_depot = np.zeros(m, dtype=np.int64)
    for i, c in enumerate(customer_coords):
        diffs = depot_coords - c
        sq = diffs[:, 0] * diffs[:, 0] + diffs[:, 1] * diffs[:, 1]
        nearest = int(np.argmin(sq))
        per_depot[nearest] += int(demands[i])
    return per_depot


def _sample_demands(
    rng: np.random.Generator,
    config: InstanceConfig,
    customer_sampling: CustomerSampling,
) -> npt.NDArray[np.int64]:
    if config.demand == "uniform":
        return sample_uniform_demands(rng, config.n, config.demand_low, config.demand_high)
    if config.demand == "bimodal":
        return sample_bimodal_demands(
            rng,
            config.n,
            light_low=config.bimodal_light_low,
            light_high=config.bimodal_light_high,
            heavy_low=config.bimodal_heavy_low,
            heavy_high=config.bimodal_heavy_high,
            light_pct=config.bimodal_light_pct,
        )
    if config.demand == "cluster_proportional":
        if customer_sampling.cluster_assignments is None or customer_sampling.cluster_sizes is None:
            raise ValueError("cluster_proportional demand requires clustered or mixed customers")
        return sample_cluster_proportional_demands(
            rng,
            customer_sampling.cluster_assignments,
            customer_sampling.cluster_sizes,
        )
    raise ValueError(f"unknown demand axis: {config.demand!r}")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_configs(path: Path | str) -> tuple[str, list[InstanceConfig]]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "pyyaml is required to load configs; install with 'pip install smio-clrp[generator]'"
        ) from exc

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    version = str(data.get("generator_version", "0.1.0"))
    entries = data.get("instances", [])
    configs = [_config_from_entry(entry) for entry in entries]
    return version, configs


def _config_from_entry(entry: dict[str, Any]) -> InstanceConfig:
    demand_range = entry["demand_range"]
    opening_cost_range = entry["opening_cost_range"]
    return InstanceConfig(
        name=str(entry["name"]),
        n=int(entry["n"]),
        m=int(entry["m"]),
        vehicle_capacity=int(entry["vehicle_capacity"]),
        route_fixed_cost=float(entry["route_fixed_cost"]),
        rho_depot_target=float(entry["rho_depot_target"]),
        rho_vehicle_target=float(entry["rho_vehicle_target"]),
        demand_low=int(demand_range[0]),
        demand_high=int(demand_range[1]),
        opening_cost_low=float(opening_cost_range[0]),
        opening_cost_high=float(opening_cost_range[1]),
        seed=int(entry["seed"]),
        spatial=str(entry.get("spatial", "uniform")),
        depot_positioning=str(entry.get("depot_positioning", "random")),
        demand=str(entry.get("demand", "uniform")),
        num_clusters=int(entry.get("num_clusters", 5)),
        bimodal_light_pct=float(entry.get("bimodal_light_pct", 0.7)),
        bimodal_light_low=int(entry.get("bimodal_light_low", 1)),
        bimodal_light_high=int(entry.get("bimodal_light_high", 5)),
        bimodal_heavy_low=int(entry.get("bimodal_heavy_low", 20)),
        bimodal_heavy_high=int(entry.get("bimodal_heavy_high", 50)),
        distance_format=str(entry.get("distance_format", "COORDS")),
        polygons_path=entry.get("polygons_path"),
        osm_extract=entry.get("osm_extract"),
        capacity_load_balanced=bool(entry.get("capacity_load_balanced", False)),
    )
