"""ZMM (Zona Metropolitana de Monterrey) polygon sampling for large-scale
FULL_MATRIX instances (SPEC §5.2).

Customer placement samples uniformly from OSM polygons tagged
``landuse=residential`` or ``landuse=commercial``. Depot placement samples
from ``landuse=industrial``. In both cases a polygon's selection
probability is proportional to its area, so the realized density matches
real land-use concentration.

Coordinate systems
------------------
Polygons come in WGS84 (lon, lat). OSRM is queried in the same CRS.
For the emitted instance file we project to UTM zone 14N (EPSG:32614),
the zone covering the Monterrey metropolitan area. Because FULL_MATRIX
instances pull distances from the matrix (SPEC §1.5), stored coordinates
are informational — UTM makes them meter-interpretable and visualizable.

This module depends on the ``generator`` extras: ``shapely`` and
``pyproj``. Import is load-time — ``zmm.py`` is only used when building
large instances.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.geometry.polygon import Polygon

from .capacities import (
    sample_depot_capacities,
    sample_depot_max_vehicles,
    sample_load_balanced_depot_capacities,
    sample_load_balanced_depot_max_vehicles,
    sample_opening_costs,
)
from .demands import sample_bimodal_demands, sample_uniform_demands
from .generator import InstanceConfig, _nearest_depot_load
from .instance import Customer, Depot, DistanceFormat, Instance
from .osrm import OSRMClient
from .screen import ScreenRejection, run_screen

__all__ = [
    "INDUSTRIAL",
    "RESIDENTIAL_COMMERCIAL",
    "generate_zmm_instance",
    "load_polygons",
    "sample_points_from_polygons",
]

_WGS84 = "EPSG:4326"
_UTM_14N = "EPSG:32614"

RESIDENTIAL_COMMERCIAL: frozenset[str] = frozenset({"residential", "commercial"})
INDUSTRIAL: frozenset[str] = frozenset({"industrial"})

_MAX_REJECTION_TRIES = 10_000


# ---------------------------------------------------------------------------
# Polygon loading
# ---------------------------------------------------------------------------


def load_polygons(path: Path | str, landuse_values: frozenset[str]) -> list[Polygon]:
    """Load a GeoJSON file and return polygons whose ``properties.landuse``
    matches one of ``landuse_values``.

    MultiPolygon geometries are expanded into their constituent Polygons
    so callers get a flat list. Features missing a ``landuse`` property
    are skipped silently.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    polygons: list[Polygon] = []
    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        if props.get("landuse") not in landuse_values:
            continue
        geom = shape(feat["geometry"])
        if geom.geom_type == "Polygon":
            polygons.append(geom)
        elif geom.geom_type == "MultiPolygon":
            for sub in geom.geoms:
                polygons.append(sub)
    return polygons


# ---------------------------------------------------------------------------
# Weighted-area sampling
# ---------------------------------------------------------------------------


def sample_points_from_polygons(
    rng: np.random.Generator, polygons: list[Polygon], n: int
) -> npt.NDArray[np.float64]:
    """Sample ``n`` points, each polygon weighted by its area.

    Returns an ``(n, 2)`` array in the polygons' CRS. Uses rejection
    sampling from each polygon's bounding box; the ``_MAX_REJECTION_TRIES``
    cap protects against degenerate (near-zero-area) polygons.
    """
    if not polygons:
        raise ValueError("no polygons available for sampling")

    areas = np.array([p.area for p in polygons], dtype=np.float64)
    total_area = areas.sum()
    if total_area <= 0:
        raise ValueError(f"polygon areas sum to {total_area}; the fixture is degenerate")
    weights = areas / total_area

    pts = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        poly_idx = int(rng.choice(len(polygons), p=weights))
        pts[i] = _sample_uniform_in_polygon(rng, polygons[poly_idx])
    return pts


def _sample_uniform_in_polygon(rng: np.random.Generator, polygon: Polygon) -> tuple[float, float]:
    minx, miny, maxx, maxy = polygon.bounds
    for _ in range(_MAX_REJECTION_TRIES):
        x = float(rng.uniform(minx, maxx))
        y = float(rng.uniform(miny, maxy))
        if polygon.contains(Point(x, y)):
            return x, y
    raise RuntimeError(
        f"rejection sampling failed for polygon with bounds "
        f"({minx}, {miny}, {maxx}, {maxy}) after {_MAX_REJECTION_TRIES} tries"
    )


# ---------------------------------------------------------------------------
# End-to-end instance build
# ---------------------------------------------------------------------------


def generate_zmm_instance(
    config: InstanceConfig,
    *,
    osrm_client: OSRMClient,
    polygons_path: Path | str,
    generator_version: str,
    osm_extract: str,
    run_screen_check: bool = True,
) -> Instance:
    """End-to-end ZMM FULL_MATRIX instance build.

    Sampling order matches :func:`smio_clrp.generator.generate_instance`
    for reusable determinism:
    customer coords → depot coords → demands → depot capacities →
    depot max vehicles → opening costs. Reordering is a breaking change
    that bumps ``generator_version`` (SPEC §5.5).

    Parameters
    ----------
    osrm_client : Any :class:`OSRMClient`. :class:`OSRMContainer` for
        production, :class:`OSRMFixture` in tests.
    polygons_path : GeoJSON file with ZMM land-use polygons.
    osm_extract : ISO date (``YYYY-MM-DD``) of the OSM extract in use.
        Required by the file format for FULL_MATRIX (SPEC §2.1).
    """
    rng = np.random.default_rng(config.seed)

    residential_commercial = load_polygons(polygons_path, RESIDENTIAL_COMMERCIAL)
    industrial = load_polygons(polygons_path, INDUSTRIAL)

    customer_lonlat = sample_points_from_polygons(rng, residential_commercial, config.n)
    depot_lonlat = sample_points_from_polygons(rng, industrial, config.m)

    if config.demand == "bimodal":
        demands = sample_bimodal_demands(
            rng,
            config.n,
            light_low=config.bimodal_light_low,
            light_high=config.bimodal_light_high,
            heavy_low=config.bimodal_heavy_low,
            heavy_high=config.bimodal_heavy_high,
            light_pct=config.bimodal_light_pct,
        )
    elif config.demand == "uniform":
        demands = sample_uniform_demands(rng, config.n, config.demand_low, config.demand_high)
    else:
        raise ValueError(
            f"ZMM instances support demand axes 'uniform' and 'bimodal'; "
            f"got {config.demand!r} (cluster_proportional requires cluster "
            f"metadata that ZMM does not track)"
        )

    # Project to UTM meters up-front so we can compute per-depot load under
    # nearest-depot assignment for the load-balanced capacity path. The
    # screen also runs on UTM coords, so this match-up matters.
    to_utm = Transformer.from_crs(_WGS84, _UTM_14N, always_xy=True)
    depot_xy = _project(to_utm, depot_lonlat)
    customer_xy = _project(to_utm, customer_lonlat)

    demand_sum = int(demands.sum())
    if config.capacity_load_balanced:
        per_depot_demand = _nearest_depot_load(customer_xy, depot_xy, demands)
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
    opening_costs_raw = sample_opening_costs(
        rng, config.m, config.opening_cost_low, config.opening_cost_high
    )
    # Same 2-decimal snap as the synthetic generator (keeps the in-memory
    # Instance byte-consistent with its serialized form).
    opening_costs = np.array([float(f"{v:.2f}") for v in opening_costs_raw], dtype=np.float64)

    # OSRM: depots first, then customers — matches the file's global node order.
    all_coords_lonlat = np.vstack([depot_lonlat, customer_lonlat])
    distance_matrix_raw = osrm_client.table(all_coords_lonlat)
    # SPEC §5.2: round to 1 decimal at emission time. Pre-rounding here so the
    # in-memory Instance equals its serialized form byte-for-byte.
    distance_matrix = np.round(distance_matrix_raw, 1)

    depots = tuple(
        Depot(
            id=i + 1,
            x=float(depot_xy[i, 0]),
            y=float(depot_xy[i, 1]),
            opening_cost=float(opening_costs[i]),
            capacity=int(depot_capacities[i]),
            max_vehicles=int(depot_max_vehicles[i]),
        )
        for i in range(config.m)
    )
    customers = tuple(
        Customer(
            id=config.m + j + 1,
            x=float(customer_xy[j, 0]),
            y=float(customer_xy[j, 1]),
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
        distance_format=DistanceFormat.FULL_MATRIX,
        seed=config.seed,
        generator_version=generator_version,
        distance_matrix=distance_matrix,
        osm_extract=osm_extract,
        license_attribution="ODbL",
    )

    if run_screen_check:
        result = run_screen(instance)
        if not result.passed:
            raise ScreenRejection(result, config.name)

    return instance


def _project(transformer: Transformer, lonlat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    out = np.zeros_like(lonlat)
    for i, (lon, lat) in enumerate(lonlat):
        x, y = transformer.transform(float(lon), float(lat))
        out[i, 0] = x
        out[i, 1] = y
    return out
