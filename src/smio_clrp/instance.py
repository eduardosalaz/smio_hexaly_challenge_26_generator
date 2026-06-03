"""Dataclasses for CLRP instances and solutions.

Node index space: depots are IDs ``1..m``, customers are IDs ``m+1..m+n``.
All references in the distance matrix and solution files use this global
1-based indexing (SPEC.md §1.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class DistanceFormat(StrEnum):
    COORDS = "COORDS"
    FULL_MATRIX = "FULL_MATRIX"


@dataclass(frozen=True)
class Depot:
    id: int
    x: float
    y: float
    opening_cost: float
    capacity: int
    max_vehicles: int


@dataclass(frozen=True)
class Customer:
    id: int
    x: float
    y: float
    demand: int


@dataclass(frozen=True)
class Route:
    depot_id: int
    customers: tuple[int, ...]


@dataclass(frozen=True)
class Instance:
    name: str
    depots: tuple[Depot, ...]
    customers: tuple[Customer, ...]
    vehicle_capacity: int
    route_fixed_cost: float
    distance_format: DistanceFormat
    seed: int
    generator_version: str
    distance_matrix: np.ndarray | None = None
    osm_extract: str | None = None
    license_attribution: str | None = None

    @property
    def m(self) -> int:
        return len(self.depots)

    @property
    def n(self) -> int:
        return len(self.customers)


@dataclass(frozen=True)
class Solution:
    instance_name: str
    cost: float
    routes: tuple[Route, ...]
    method_tag: str | None = None

    @property
    def depots_opened(self) -> int:
        return len({r.depot_id for r in self.routes})
