"""Solution verifier for the SMIO-Hexaly CLRP Challenge 2026.

Depends only on numpy (for fast distance-matrix parsing) and the stdlib. Does
not import from :mod:`smio_clrp`; the instance and solution parsers are
reimplemented here to respect the package-boundary rule in CLAUDE.md and
SPEC.md §6.1.

Check order follows SPEC.md §3.2 exactly. Errors accumulate across checks
rather than short-circuiting, so a single verification run reports every
infeasibility it can identify.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

__all__ = [
    "COST_TOLERANCE",
    "VerificationResult",
    "parse_instance",
    "verify",
    "verify_solution",
]

COST_TOLERANCE: float = 1e-4

_DISTANCE_FORMATS = frozenset({"COORDS", "FULL_MATRIX"})
_INSTANCE_SCALAR_KEYS = frozenset(
    {
        "NAME",
        "CUSTOMERS",
        "DEPOTS",
        "VEHICLE_CAPACITY",
        "ROUTE_FIXED_COST",
        "DISTANCE_FORMAT",
    }
)
_UTF8_BOM = b"\xef\xbb\xbf"


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------


@dataclass
class VerificationResult:
    feasible: bool
    reported_cost: float | None
    recomputed_cost: float
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal parsed types (0-based indexing; depots 0..m-1, customers m..m+n-1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _ParsedInstance:
    name: str
    m: int
    n: int
    vehicle_capacity: int
    route_fixed_cost: float
    distance_format: str
    coords: tuple[tuple[float, float], ...]
    opening_costs: tuple[float, ...]
    depot_capacities: tuple[int, ...]
    depot_max_vehicles: tuple[int, ...]
    demands: tuple[int, ...]
    distance_matrix: np.ndarray | None  # (m+n)x(m+n) float64; FULL_MATRIX only


@dataclass(frozen=True)
class _ParsedRoute:
    depot_id: int  # 1-based
    customers: tuple[int, ...]  # 1-based IDs in visit order


@dataclass(frozen=True, eq=False)
class _ParsedSolution:
    instance_name: str
    reported_cost: float
    routes: tuple[_ParsedRoute, ...]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_instance(instance_path: Path | str) -> _ParsedInstance:
    """Parse an instance once into a reusable object.

    The distance-matrix parse dominates verification time on large FULL_MATRIX
    instances, so a caller that verifies many solutions against the same
    instance should parse once and cache the result, then call
    :func:`verify_solution` per submission. The returned object is opaque and
    immutable; treat it as a handle.
    """
    return _parse_instance(Path(instance_path))


def verify_solution(
    instance: _ParsedInstance, solution_path: Path | str
) -> VerificationResult:
    """Verify a solution against an already-parsed instance (see :func:`parse_instance`)."""
    errors: list[str] = []

    try:
        solution = _parse_solution(Path(solution_path))
    except (OSError, ValueError) as exc:
        errors.append(f"solution parse error: {exc}")
        return VerificationResult(
            feasible=False, reported_cost=None, recomputed_cost=0.0, errors=errors
        )

    # SPEC §3.2: checks 3-7 run on parsed state and accumulate errors.
    _check_customer_coverage(instance, solution, errors)
    _check_depot_ids_valid(instance, solution, errors)
    _check_route_capacity(instance, solution, errors)
    _check_depot_capacity(instance, solution, errors)
    _check_depot_vehicle_count(instance, solution, errors)

    # SPEC §3.2 check 8: cost match (only meaningful if all IDs are in range,
    # but the recomputation is robust to out-of-range IDs by treating them as
    # zero-contribution — the coverage/id checks already flagged those).
    recomputed_cost = _compute_cost(instance, solution)
    if abs(recomputed_cost - solution.reported_cost) > COST_TOLERANCE:
        errors.append(
            f"reported cost {solution.reported_cost:.4f} differs from recomputed "
            f"{recomputed_cost:.4f} by "
            f"{abs(recomputed_cost - solution.reported_cost):.6g} "
            f"(tolerance {COST_TOLERANCE})"
        )

    return VerificationResult(
        feasible=not errors,
        reported_cost=solution.reported_cost,
        recomputed_cost=recomputed_cost,
        errors=errors,
    )


def verify(instance_path: Path | str, solution_path: Path | str) -> VerificationResult:
    """Parse the instance and verify the solution in one call.

    Convenience wrapper over :func:`parse_instance` + :func:`verify_solution`.
    Callers verifying many solutions against the same instance should use those
    two directly and cache the parsed instance.
    """
    try:
        instance = parse_instance(instance_path)
    except (OSError, ValueError) as exc:
        return VerificationResult(
            feasible=False,
            reported_cost=None,
            recomputed_cost=0.0,
            errors=[f"instance parse error: {exc}"],
        )
    return verify_solution(instance, solution_path)


# ---------------------------------------------------------------------------
# Instance parsing
# ---------------------------------------------------------------------------


def _iter_lines(text: str) -> Iterator[tuple[int, str]]:
    for i, raw in enumerate(text.split("\n"), start=1):
        yield i, raw.rstrip("\r")


def _next_nonblank(it: Iterator[tuple[int, str]], context: str) -> tuple[int, str]:
    for ln_no, line in it:
        if line:
            return ln_no, line
    raise ValueError(f"unexpected end of file: {context}")


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(_UTF8_BOM):
        raise ValueError(f"{path}: UTF-8 BOM detected; files must be UTF-8 without BOM")
    return raw.decode("utf-8")


def _parse_instance(path: Path) -> _ParsedInstance:
    text = _read_text(path)
    it = _iter_lines(text)

    scalars: dict[str, str] = {}
    header: dict[str, str] = {}

    for ln_no, line in it:
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if "=" in body:
                key, _, value = body.partition("=")
                header[key.strip()] = value.strip()
            continue
        if line == "DEPOT_SECTION":
            break
        if ":" not in line:
            raise ValueError(f"line {ln_no}: expected 'KEY : VALUE', got {line!r}")
        key, _, value = line.partition(":")
        key = key.strip()
        if key not in _INSTANCE_SCALAR_KEYS:
            raise ValueError(f"line {ln_no}: unknown scalar key {key!r}")
        if key in scalars:
            raise ValueError(f"line {ln_no}: duplicate scalar {key!r}")
        scalars[key] = value.strip()
    else:
        raise ValueError("missing DEPOT_SECTION")

    missing_scalars = _INSTANCE_SCALAR_KEYS - set(scalars)
    if missing_scalars:
        raise ValueError(f"missing required scalar(s): {sorted(missing_scalars)}")
    if "seed" not in header:
        raise ValueError("missing required header comment '# seed='")
    if "generator_version" not in header:
        raise ValueError("missing required header comment '# generator_version='")

    name = scalars["NAME"]
    n = int(scalars["CUSTOMERS"])
    m = int(scalars["DEPOTS"])
    if m <= 0 or n <= 0:
        raise ValueError(f"m and n must be positive, got m={m}, n={n}")
    vehicle_capacity = int(scalars["VEHICLE_CAPACITY"])
    route_fixed_cost = float(scalars["ROUTE_FIXED_COST"])
    distance_format = scalars["DISTANCE_FORMAT"]
    if distance_format not in _DISTANCE_FORMATS:
        raise ValueError(f"invalid DISTANCE_FORMAT: {distance_format!r}")
    if distance_format == "FULL_MATRIX" and "osm_extract" not in header:
        raise ValueError(
            "FULL_MATRIX instances require '# osm_extract=<YYYY-MM-DD>' header comment"
        )

    coords_list: list[tuple[float, float]] = []
    opening_costs_list: list[float] = []
    depot_capacities_list: list[int] = []
    depot_max_vehicles_list: list[int] = []

    for i in range(m):
        ln_no, line = _next_nonblank(it, f"expected {m} depot rows after DEPOT_SECTION")
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(
                f"line {ln_no}: depot row needs 6 fields (id x y opening_cost "
                f"capacity max_vehicles), got {len(parts)}"
            )
        if int(parts[0]) != i + 1:
            raise ValueError(
                f"line {ln_no}: depot IDs must be 1..{m}; expected {i + 1}, got {parts[0]}"
            )
        coords_list.append((float(parts[1]), float(parts[2])))
        opening_costs_list.append(float(parts[3]))
        depot_capacities_list.append(int(parts[4]))
        depot_max_vehicles_list.append(int(parts[5]))

    ln_no, line = _next_nonblank(it, "expected CUSTOMER_SECTION after depot rows")
    if line != "CUSTOMER_SECTION":
        raise ValueError(f"line {ln_no}: expected CUSTOMER_SECTION, got {line!r}")

    demands_list: list[int] = []
    for i in range(n):
        ln_no, line = _next_nonblank(it, f"expected {n} customer rows")
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(
                f"line {ln_no}: customer row needs 4 fields (id x y demand), got {len(parts)}"
            )
        expected_id = m + i + 1
        if int(parts[0]) != expected_id:
            raise ValueError(
                f"line {ln_no}: customer IDs must be {m + 1}..{m + n}; "
                f"expected {expected_id}, got {parts[0]}"
            )
        coords_list.append((float(parts[1]), float(parts[2])))
        demands_list.append(int(parts[3]))

    distance_matrix: np.ndarray | None = None
    ln_no, line = _next_nonblank(it, "expected DISTANCE_SECTION or EOF")
    if distance_format == "FULL_MATRIX":
        if line != "DISTANCE_SECTION":
            raise ValueError(f"line {ln_no}: FULL_MATRIX requires DISTANCE_SECTION, got {line!r}")
        total = m + n
        # Parse the (m+n)x(m+n) matrix into a contiguous float64 ndarray. numpy
        # converts each row's string fields in C — orders of magnitude faster
        # than a per-entry Python float() over millions of cells, and far more
        # compact in memory (one float64 array vs. tuple-of-tuples of boxed
        # Python floats), which is what makes a parsed instance cheap to cache.
        # The stored values are the identical IEEE-754 doubles float() produces,
        # so recomputed costs are unchanged.
        matrix = np.empty((total, total), dtype=np.float64)
        for row in range(total):
            ln_no, line = _next_nonblank(it, f"expected {total} matrix rows")
            parts = line.split()
            if len(parts) != total:
                raise ValueError(
                    f"line {ln_no}: distance row {row} needs {total} values, got {len(parts)}"
                )
            try:
                matrix[row] = parts  # numpy str->float64; raises ValueError on non-numeric
            except ValueError as exc:
                raise ValueError(
                    f"line {ln_no}: distance row {row} has a non-numeric value ({exc})"
                ) from exc
        distance_matrix = matrix
        ln_no, line = _next_nonblank(it, "expected EOF after DISTANCE_SECTION")
        if line != "EOF":
            raise ValueError(f"line {ln_no}: expected EOF, got {line!r}")
    else:
        if line != "EOF":
            raise ValueError(f"line {ln_no}: expected EOF, got {line!r}")

    for ln_no, line in it:
        if line:
            raise ValueError(f"line {ln_no}: unexpected content after EOF: {line!r}")

    return _ParsedInstance(
        name=name,
        m=m,
        n=n,
        vehicle_capacity=vehicle_capacity,
        route_fixed_cost=route_fixed_cost,
        distance_format=distance_format,
        coords=tuple(coords_list),
        opening_costs=tuple(opening_costs_list),
        depot_capacities=tuple(depot_capacities_list),
        depot_max_vehicles=tuple(depot_max_vehicles_list),
        demands=tuple(demands_list),
        distance_matrix=distance_matrix,
    )


# ---------------------------------------------------------------------------
# Solution parsing
# ---------------------------------------------------------------------------


def _parse_solution(path: Path) -> _ParsedSolution:
    text = _read_text(path)
    it = _iter_lines(text)

    instance_name: str | None = None
    reported_cost: float | None = None
    declared_depots_opened: int | None = None
    declared_routes: int | None = None
    routes: list[_ParsedRoute] = []
    current_depot: int | None = None
    saw_eof = False

    for ln_no, line in it:
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if "=" in body:
                key, _, value = body.partition("=")
                if key.strip() == "instance":
                    instance_name = value.strip()
            continue
        if line == "EOF":
            saw_eof = True
            break
        if line.startswith("DEPOT "):
            current_depot = int(line[len("DEPOT ") :].strip())
            continue
        if ":" not in line:
            raise ValueError(f"line {ln_no}: expected 'KEY : VALUE', got {line!r}")
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if key == "COST":
            reported_cost = float(value)
        elif key == "DEPOTS_OPENED":
            declared_depots_opened = int(value)
        elif key == "ROUTES":
            declared_routes = int(value)
        elif key == "ROUTE":
            if current_depot is None:
                raise ValueError(f"line {ln_no}: ROUTE before any DEPOT block")
            tokens = value.split()
            if not tokens:
                raise ValueError(f"line {ln_no}: empty route is rejected (SPEC §2.2)")
            routes.append(
                _ParsedRoute(
                    depot_id=current_depot,
                    customers=tuple(int(t) for t in tokens),
                )
            )
        else:
            raise ValueError(f"line {ln_no}: unknown solution key {key!r}")

    if not saw_eof:
        raise ValueError("missing EOF line")
    if instance_name is None:
        raise ValueError("missing '# instance=' header comment")
    if reported_cost is None:
        raise ValueError("missing COST line")

    if declared_routes is not None and declared_routes != len(routes):
        raise ValueError(f"ROUTES declared {declared_routes} but found {len(routes)} ROUTE lines")
    if declared_depots_opened is not None:
        actual = len({r.depot_id for r in routes})
        if declared_depots_opened != actual:
            raise ValueError(
                f"DEPOTS_OPENED declared {declared_depots_opened} but found "
                f"{actual} distinct DEPOT blocks"
            )

    for ln_no, line in it:
        if line:
            raise ValueError(f"line {ln_no}: unexpected content after EOF: {line!r}")

    return _ParsedSolution(
        instance_name=instance_name,
        reported_cost=reported_cost,
        routes=tuple(routes),
    )


# ---------------------------------------------------------------------------
# Verification checks (SPEC §3.2)
# ---------------------------------------------------------------------------


def _check_customer_coverage(
    instance: _ParsedInstance, solution: _ParsedSolution, errors: list[str]
) -> None:
    visit_count: dict[int, int] = {}
    for route in solution.routes:
        for c in route.customers:
            visit_count[c] = visit_count.get(c, 0) + 1

    expected = set(range(instance.m + 1, instance.m + instance.n + 1))
    visited = set(visit_count)

    out_of_range = sorted(c for c in visited if c not in expected)
    if out_of_range:
        errors.append(
            f"customer IDs not in range {instance.m + 1}..{instance.m + instance.n}: {out_of_range}"
        )

    duplicates = sorted(c for c, cnt in visit_count.items() if cnt > 1)
    if duplicates:
        errors.append(f"customers visited more than once: {duplicates}")

    missing = sorted(expected - visited)
    if missing:
        errors.append(f"customers never visited: {missing}")


def _check_depot_ids_valid(
    instance: _ParsedInstance, solution: _ParsedSolution, errors: list[str]
) -> None:
    for route_idx, route in enumerate(solution.routes):
        if not (1 <= route.depot_id <= instance.m):
            errors.append(
                f"route #{route_idx} uses depot_id {route.depot_id} outside "
                f"valid range 1..{instance.m}"
            )


def _check_route_capacity(
    instance: _ParsedInstance, solution: _ParsedSolution, errors: list[str]
) -> None:
    for route_idx, route in enumerate(solution.routes):
        demand = _sum_route_demand(instance, route)
        if demand > instance.vehicle_capacity:
            errors.append(
                f"route #{route_idx} (depot {route.depot_id}) demand {demand} "
                f"exceeds vehicle capacity Q={instance.vehicle_capacity}"
            )


def _check_depot_capacity(
    instance: _ParsedInstance, solution: _ParsedSolution, errors: list[str]
) -> None:
    depot_demand: dict[int, int] = {}
    for route in solution.routes:
        depot_demand[route.depot_id] = depot_demand.get(route.depot_id, 0) + _sum_route_demand(
            instance, route
        )
    for depot_id, demand in sorted(depot_demand.items()):
        if 1 <= depot_id <= instance.m:
            capacity = instance.depot_capacities[depot_id - 1]
            if demand > capacity:
                errors.append(
                    f"depot {depot_id} total assigned demand {demand} exceeds "
                    f"its capacity W_i={capacity}"
                )


def _check_depot_vehicle_count(
    instance: _ParsedInstance, solution: _ParsedSolution, errors: list[str]
) -> None:
    route_counts: dict[int, int] = {}
    for route in solution.routes:
        route_counts[route.depot_id] = route_counts.get(route.depot_id, 0) + 1
    for depot_id, count in sorted(route_counts.items()):
        if 1 <= depot_id <= instance.m:
            max_v = instance.depot_max_vehicles[depot_id - 1]
            if count > max_v:
                errors.append(f"depot {depot_id} has {count} routes, exceeds V_i={max_v}")


# ---------------------------------------------------------------------------
# Cost recomputation (SPEC §1.5, §3.3)
# ---------------------------------------------------------------------------


def _sum_route_demand(instance: _ParsedInstance, route: _ParsedRoute) -> int:
    total = 0
    for c_id in route.customers:
        idx = c_id - instance.m - 1
        if 0 <= idx < instance.n:
            total += instance.demands[idx]
    return total


def _compute_cost(instance: _ParsedInstance, solution: _ParsedSolution) -> float:
    open_depots = {r.depot_id for r in solution.routes}
    total = 0.0
    for depot_id in open_depots:
        if 1 <= depot_id <= instance.m:
            total += instance.opening_costs[depot_id - 1]
    total += instance.route_fixed_cost * len(solution.routes)
    for route in solution.routes:
        total += _route_distance(instance, route)
    return total


def _route_distance(instance: _ParsedInstance, route: _ParsedRoute) -> float:
    depot_node = route.depot_id - 1  # global 0-based index
    nodes: list[int] = [depot_node]
    for c_id in route.customers:
        nodes.append(c_id - 1)
    nodes.append(depot_node)

    total = 0.0
    for a, b in pairwise(nodes):
        total += _edge_cost(instance, a, b)
    return total


def _edge_cost(instance: _ParsedInstance, a: int, b: int) -> float:
    total_nodes = instance.m + instance.n
    if not (0 <= a < total_nodes and 0 <= b < total_nodes):
        return 0.0
    if instance.distance_format == "FULL_MATRIX":
        assert instance.distance_matrix is not None
        return float(instance.distance_matrix[a, b])
    ax, ay = instance.coords[a]
    bx, by = instance.coords[b]
    dx = ax - bx
    dy = ay - by
    # SPEC §1.5: pairwise rounding, BEFORE summation. Enforced at call site.
    return round(math.sqrt(dx * dx + dy * dy), 1)
