"""Gurobi MIP solver for small CLRP instances — verifier validation tool.

Not part of the shipped packages. Lives outside ``src/`` deliberately:
SPEC §8 keeps Hexaly's solver out of scope, and Gurobi requires a license
that competition teams can't be assumed to have. The job here is narrow:
produce *independently optimal* solutions for small instances so that
``smio_clrp_verify`` can be validated against them, complementing the
hand-fabricated fixture solutions whose feasibility was hand-checked.

Formulation
-----------
Arc-flow CLRP with MTZ subtour elimination. One vehicle per
``(depot, slot)`` index, with V_i slots per depot — depot-side symmetry
between equivalent slots is left in (acceptable at this size). Distances
are pre-rounded to 1 decimal at model build time so the MIP objective
matches the verifier's pairwise-rounding convention exactly (SPEC §1.5).

Usage::

    python scripts/mip_solve.py <instance.txt> [-o out.sol.txt]
                                [--time-limit 60] [--verbose]

Programmatic::

    from scripts.mip_solve import solve_clrp
    sol = solve_clrp(instance, time_limit=30.0)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

from smio_clrp.distances import euclidean_edge
from smio_clrp.instance import DistanceFormat, Instance, Route, Solution
from smio_clrp.io import read_instance, write_solution


def solve_clrp(
    instance: Instance,
    time_limit: float = 60.0,
    output_flag: int = 0,
    mip_gap: float = 1e-6,
) -> Solution:
    if instance.distance_format is not DistanceFormat.COORDS:
        raise NotImplementedError(
            "MIP supports COORDS instances only; FULL_MATRIX would need "
            "the matrix wired in as constants."
        )

    m = instance.m
    n = instance.n
    Q = instance.vehicle_capacity
    g = instance.route_fixed_cost

    depots_idx = list(range(m))
    customers_idx = list(range(m, m + n))
    all_nodes = depots_idx + customers_idx

    coords = [(d.x, d.y) for d in instance.depots] + [(c.x, c.y) for c in instance.customers]
    dist: dict[tuple[int, int], float] = {}
    for a in all_nodes:
        for b in all_nodes:
            if a != b:
                dist[a, b] = euclidean_edge(coords[a], coords[b])

    demand = [c.demand for c in instance.customers]
    opening_cost = [d.opening_cost for d in instance.depots]
    W = [d.capacity for d in instance.depots]
    V = [d.max_vehicles for d in instance.depots]

    vehicles: list[tuple[int, int]] = [(i, k) for i in range(m) for k in range(V[i])]
    num_v = len(vehicles)

    model = gp.Model("clrp")
    model.setParam("OutputFlag", output_flag)
    model.setParam("TimeLimit", time_limit)
    model.setParam("MIPGap", mip_gap)

    # x[v, a, b]: vehicle v traverses arc a -> b. Only define arcs valid
    # for that vehicle (its depot or any customer).
    x: dict[tuple[int, int, int], gp.Var] = {}
    for v_idx, (vi, _) in enumerate(vehicles):
        for a in all_nodes:
            if a < m and a != vi:
                continue
            for b in all_nodes:
                if b < m and b != vi:
                    continue
                if a == b:
                    continue
                x[v_idx, a, b] = model.addVar(vtype=GRB.BINARY, name=f"x[{v_idx},{a},{b}]")

    y = model.addVars(m, vtype=GRB.BINARY, name="y")
    used = model.addVars(num_v, vtype=GRB.BINARY, name="used")

    # MTZ ordering variables, one per (vehicle, customer).
    u: dict[tuple[int, int], gp.Var] = {}
    for v_idx in range(num_v):
        for j in customers_idx:
            u[v_idx, j] = model.addVar(lb=1, ub=n, vtype=GRB.CONTINUOUS, name=f"u[{v_idx},{j}]")

    # 1. Each customer is served exactly once.
    for j in customers_idx:
        model.addConstr(
            gp.quicksum(x[v, a, j] for v in range(num_v) for a in all_nodes if (v, a, j) in x) == 1,
            name=f"visit[{j}]",
        )

    # 2. Flow conservation at every node, per vehicle.
    for v_idx in range(num_v):
        for b in all_nodes:
            inflow = gp.quicksum(x[v_idx, a, b] for a in all_nodes if (v_idx, a, b) in x)
            outflow = gp.quicksum(x[v_idx, b, c] for c in all_nodes if (v_idx, b, c) in x)
            model.addConstr(inflow == outflow, name=f"flow[{v_idx},{b}]")

    # 3. Vehicle leaves its depot iff it is "used".
    for v_idx, (vi, _) in enumerate(vehicles):
        depot_out = gp.quicksum(x[v_idx, vi, b] for b in all_nodes if (v_idx, vi, b) in x)
        model.addConstr(depot_out == used[v_idx], name=f"depart[{v_idx}]")

    # 4. Per-route demand <= Q (only when used; demand is 0 when not).
    for v_idx in range(num_v):
        route_demand = gp.quicksum(
            demand[j - m] * x[v_idx, a, j]
            for j in customers_idx
            for a in all_nodes
            if (v_idx, a, j) in x
        )
        model.addConstr(route_demand <= Q * used[v_idx], name=f"cap[{v_idx}]")

    # 5. Per-depot demand <= W_i.
    for i in range(m):
        depot_vehicles = [v for v, (vi, _) in enumerate(vehicles) if vi == i]
        depot_demand = gp.quicksum(
            demand[j - m] * x[v, a, j]
            for v in depot_vehicles
            for j in customers_idx
            for a in all_nodes
            if (v, a, j) in x
        )
        model.addConstr(depot_demand <= W[i] * y[i], name=f"W[{i}]")

    # 6. Vehicle in use implies depot is open. (V_i is implicit in
    #    vehicle slot count — no extra constraint needed.)
    for v_idx, (vi, _) in enumerate(vehicles):
        model.addConstr(used[v_idx] <= y[vi], name=f"open[{v_idx}]")

    # 7. MTZ subtour elimination on customer-to-customer arcs.
    for v_idx in range(num_v):
        for j in customers_idx:
            for j2 in customers_idx:
                if j != j2 and (v_idx, j, j2) in x:
                    model.addConstr(
                        u[v_idx, j] - u[v_idx, j2] + n * x[v_idx, j, j2] <= n - 1,
                        name=f"mtz[{v_idx},{j},{j2}]",
                    )

    model.setObjective(
        gp.quicksum(opening_cost[i] * y[i] for i in range(m))
        + g * gp.quicksum(used[v] for v in range(num_v))
        + gp.quicksum(dist[a, b] * x[v, a, b] for (v, a, b) in x),
        GRB.MINIMIZE,
    )

    model.optimize()

    if model.SolCount < 1:
        raise RuntimeError(
            f"Gurobi returned no feasible solution (status={model.Status}). "
            f"Try a longer --time-limit or a smaller instance."
        )

    routes = _extract_routes(x, used, vehicles, all_nodes)
    return Solution(
        instance_name=instance.name,
        cost=float(model.ObjVal),
        routes=tuple(routes),
        method_tag="gurobi-mip",
    )


def _extract_routes(
    x: dict[tuple[int, int, int], gp.Var],
    used: gp.tupledict,
    vehicles: list[tuple[int, int]],
    all_nodes: list[int],
) -> list[Route]:
    routes: list[Route] = []
    for v_idx, (vi, _) in enumerate(vehicles):
        if used[v_idx].X < 0.5:
            continue
        depot_node = vi
        path: list[int] = []
        current = depot_node
        # Follow the active arc out of the current node until we return to depot.
        # Bounded by number of customers as a safety cap.
        for _ in range(len(all_nodes) + 1):
            next_node: int | None = None
            for b in all_nodes:
                if (v_idx, current, b) in x and x[v_idx, current, b].X > 0.5:
                    next_node = b
                    break
            if next_node is None or next_node == depot_node:
                break
            path.append(next_node + 1)  # convert 0-based global to 1-based ID
            current = next_node
        if path:
            routes.append(Route(depot_id=vi + 1, customers=tuple(path)))
    return routes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mip_solve",
        description=(
            "MIP solver for small CLRP instances (verifier validation tool). "
            "Not part of the shipped smio-clrp packages."
        ),
    )
    parser.add_argument("instance", type=Path, help="Path to instance .txt file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output solution path (default: <instance>.sol.txt next to the input)",
    )
    parser.add_argument("--time-limit", type=float, default=1800.0)
    parser.add_argument("--verbose", action="store_true", help="Show Gurobi log")
    args = parser.parse_args(argv)

    instance = read_instance(args.instance)
    solution = solve_clrp(
        instance,
        time_limit=args.time_limit,
        output_flag=1 if args.verbose else 0,
    )

    output = args.output if args.output else args.instance.with_suffix(".sol.txt")
    write_solution(solution, output)
    print(
        f"wrote {output} (cost={solution.cost:.4f}, routes={len(solution.routes)}, "
        f"depots_opened={solution.depots_opened})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
