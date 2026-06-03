"""Feasibility and triviality screen for candidate CLRP instances.

SPEC §5.4 defines the screen. Its job is to reject degenerate instances
before they enter the released set — **not** to solve them. Per
SPEC.md §5.4: the screen's output is never emitted as a solution.

The heuristic is deliberately dumb:

1. Assign every customer to its geographically nearest depot (ties broken
   by lower depot ID for determinism).
2. Run First-Fit Decreasing bin-packing of the assigned customers into
   routes of capacity ``Q`` at each depot.
3. Reject if any depot exceeds ``W_i`` or ``V_i`` under this assignment,
   or if any customer has demand > ``Q``.

A smarter heuristic could rescue instances the screen rejects. That is
intentional: instances that survive only under clever rebalancing are
exactly the ones we want to reject from the official set, because the
challenge is supposed to stress the location-routing interaction, and
a mishap-prone nearest-depot assignment is the simplest plausible
failure mode teams could encounter.

Triviality (SPEC §5.4 second condition) is narrowly defined here as
"every FFD route has exactly one customer" — i.e., ``Q`` is so small
the instance degenerates to a pure facility-location problem. The
alternative 1%-constructive-bound clustering trigger is deferred until
the official design matrix (milestone 8+) needs it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .distances import euclidean_edge
from .instance import Instance, Route


@dataclass(frozen=True)
class ScreenResult:
    passed: bool
    feasible: bool
    non_trivial: bool
    reasons: tuple[str, ...]
    assignments: tuple[tuple[int, ...], ...]
    routes: tuple[Route, ...]


class ScreenRejection(Exception):
    """Raised when a generated instance fails the screen."""

    def __init__(self, result: ScreenResult, instance_name: str) -> None:
        self.result = result
        self.instance_name = instance_name
        reason_str = "; ".join(result.reasons) if result.reasons else "unknown"
        super().__init__(f"screen rejected '{instance_name}': {reason_str}")


def run_screen(instance: Instance) -> ScreenResult:
    assignments = _nearest_depot_assignment(instance)
    routes, feasibility_reasons = _ffd_pack(instance, assignments)
    feasible = not feasibility_reasons

    triviality_reasons: list[str] = []
    if feasible and routes and len(routes) == instance.n:
        triviality_reasons.append(
            f"trivial: {instance.n} customers packed into {instance.n} single-customer routes"
        )
    non_trivial = not triviality_reasons

    return ScreenResult(
        passed=feasible and non_trivial,
        feasible=feasible,
        non_trivial=non_trivial,
        reasons=tuple(feasibility_reasons + triviality_reasons),
        assignments=tuple(tuple(a) for a in assignments),
        routes=tuple(routes),
    )


def _nearest_depot_assignment(instance: Instance) -> list[list[int]]:
    per_depot: list[list[int]] = [[] for _ in range(instance.m)]
    for cust in instance.customers:
        best_idx = 0
        best_dist = euclidean_edge((cust.x, cust.y), (instance.depots[0].x, instance.depots[0].y))
        for i in range(1, instance.m):
            d = euclidean_edge((cust.x, cust.y), (instance.depots[i].x, instance.depots[i].y))
            # Strict ``<`` means ties keep the earlier (lower-ID) depot.
            if d < best_dist:
                best_dist = d
                best_idx = i
        per_depot[best_idx].append(cust.id)
    return per_depot


def _ffd_pack(instance: Instance, assignments: list[list[int]]) -> tuple[list[Route], list[str]]:
    reasons: list[str] = []
    routes: list[Route] = []
    demand_by_id = {c.id: c.demand for c in instance.customers}
    Q = instance.vehicle_capacity

    for depot_idx, customer_ids in enumerate(assignments):
        depot = instance.depots[depot_idx]
        total_demand = sum(demand_by_id[cid] for cid in customer_ids)
        if total_demand > depot.capacity:
            reasons.append(
                f"depot {depot.id} nearest-depot demand {total_demand} exceeds W_i={depot.capacity}"
            )
            continue

        # FFD: largest demand first, stable tie-break on customer ID.
        sorted_ids = sorted(customer_ids, key=lambda cid: (-demand_by_id[cid], cid))

        depot_route_members: list[list[int]] = []
        depot_loads: list[int] = []
        over_Q_customers: list[int] = []
        for cid in sorted_ids:
            demand = demand_by_id[cid]
            if demand > Q:
                over_Q_customers.append(cid)
                continue
            placed = False
            for i, load in enumerate(depot_loads):
                if load + demand <= Q:
                    depot_route_members[i].append(cid)
                    depot_loads[i] = load + demand
                    placed = True
                    break
            if not placed:
                depot_route_members.append([cid])
                depot_loads.append(demand)

        if over_Q_customers:
            reasons.append(f"customers with demand > Q={Q} at depot {depot.id}: {over_Q_customers}")
            continue

        if len(depot_route_members) > depot.max_vehicles:
            reasons.append(
                f"depot {depot.id} FFD requires {len(depot_route_members)} routes, "
                f"exceeds V_i={depot.max_vehicles}"
            )
            continue

        for route_cids in depot_route_members:
            routes.append(Route(depot_id=depot.id, customers=tuple(route_cids)))

    return routes, reasons
