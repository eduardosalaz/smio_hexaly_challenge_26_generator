"""Read and write CLRP instance and solution files.

The writer is strict-canonical: LF line endings, UTF-8 without BOM, fixed
decimal precision per field class. Any file produced by :func:`write_instance`
or :func:`write_solution` round-trips byte-identical through the matching
reader. The reader is tolerant of trailing ``\\r`` on lines and of extra
blank lines, but rejects BOMs and unknown structural keys.

File formats are normative in SPEC.md §2.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .instance import (
    Customer,
    Depot,
    DistanceFormat,
    Instance,
    Route,
    Solution,
)

_UTF8_BOM = b"\xef\xbb\xbf"

_INSTANCE_SCALAR_KEYS = (
    "NAME",
    "CUSTOMERS",
    "DEPOTS",
    "VEHICLE_CAPACITY",
    "ROUTE_FIXED_COST",
    "DISTANCE_FORMAT",
)
_INSTANCE_HEADER_COMMENT_KEYS = ("seed", "generator_version", "osm_extract", "license")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def read_instance(path: Path | str) -> Instance:
    return _parse_instance(_read_text(path))


def write_instance(instance: Instance, path: Path | str) -> None:
    Path(path).write_bytes(_serialize_instance(instance).encode("utf-8"))


def read_solution(path: Path | str) -> Solution:
    return _parse_solution(_read_text(path))


def write_solution(solution: Solution, path: Path | str) -> None:
    Path(path).write_bytes(_serialize_solution(solution).encode("utf-8"))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _read_text(path: Path | str) -> str:
    raw = Path(path).read_bytes()
    if raw.startswith(_UTF8_BOM):
        raise ValueError(f"{path}: UTF-8 BOM detected; files must be UTF-8 without BOM")
    return raw.decode("utf-8")


def _iter_lines(text: str) -> Iterator[tuple[int, str]]:
    for i, raw in enumerate(text.split("\n"), start=1):
        yield i, raw.rstrip("\r")


def _parse_comment(line: str) -> tuple[str, str] | None:
    body = line[1:].strip()
    if "=" not in body:
        return None
    key, _, value = body.partition("=")
    return key.strip(), value.strip()


def _parse_kv(line: str, ln_no: int) -> tuple[str, str]:
    if ":" not in line:
        raise ValueError(f"line {ln_no}: expected 'KEY : VALUE', got {line!r}")
    key, _, value = line.partition(":")
    return key.strip(), value.strip()


# ---------------------------------------------------------------------------
# Instance parsing
# ---------------------------------------------------------------------------


def _parse_instance(text: str) -> Instance:
    it = _iter_lines(text)

    header: dict[str, str] = {}
    scalars: dict[str, str] = {}

    for ln_no, line in it:
        if not line:
            continue
        if line.startswith("#"):
            parsed = _parse_comment(line)
            if parsed is None:
                continue
            key, value = parsed
            if key not in _INSTANCE_HEADER_COMMENT_KEYS:
                continue
            if key in header:
                raise ValueError(f"line {ln_no}: duplicate header comment '# {key}='")
            header[key] = value
            continue
        if line == "DEPOT_SECTION":
            break
        key, value = _parse_kv(line, ln_no)
        if key not in _INSTANCE_SCALAR_KEYS:
            raise ValueError(f"line {ln_no}: unknown scalar key {key!r}")
        if key in scalars:
            raise ValueError(f"line {ln_no}: duplicate scalar {key!r}")
        scalars[key] = value
    else:
        raise ValueError("missing DEPOT_SECTION")

    missing = [k for k in _INSTANCE_SCALAR_KEYS if k not in scalars]
    if missing:
        raise ValueError(f"missing required scalar(s): {missing}")

    name = scalars["NAME"]
    n = int(scalars["CUSTOMERS"])
    m = int(scalars["DEPOTS"])
    vehicle_capacity = int(scalars["VEHICLE_CAPACITY"])
    route_fixed_cost = float(scalars["ROUTE_FIXED_COST"])
    distance_format = DistanceFormat(scalars["DISTANCE_FORMAT"])

    if "seed" not in header:
        raise ValueError("missing required header comment '# seed='")
    if "generator_version" not in header:
        raise ValueError("missing required header comment '# generator_version='")
    if distance_format is DistanceFormat.FULL_MATRIX and "osm_extract" not in header:
        raise ValueError(
            "FULL_MATRIX instances require '# osm_extract=<YYYY-MM-DD>' header comment"
        )

    depots = _parse_depot_section(it, m)
    customers = _parse_customer_section(it, m, n)
    distance_matrix = _parse_optional_distance_section(it, distance_format, m + n)
    _expect_eof(it)

    return Instance(
        name=name,
        depots=depots,
        customers=customers,
        vehicle_capacity=vehicle_capacity,
        route_fixed_cost=route_fixed_cost,
        distance_format=distance_format,
        seed=int(header["seed"]),
        generator_version=header["generator_version"],
        distance_matrix=distance_matrix,
        osm_extract=header.get("osm_extract"),
        license_attribution=header.get("license"),
    )


def _parse_depot_section(it: Iterator[tuple[int, str]], m: int) -> tuple[Depot, ...]:
    depots: list[Depot] = []
    for expected_id in range(1, m + 1):
        ln_no, line = _next_nonblank(it, f"expected {m} depot rows after DEPOT_SECTION")
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(
                f"line {ln_no}: depot row needs 6 fields (id x y opening_cost "
                f"capacity max_vehicles), got {len(parts)}"
            )
        depot_id = int(parts[0])
        if depot_id != expected_id:
            raise ValueError(
                f"line {ln_no}: depot IDs must be sequential 1..{m}; expected "
                f"{expected_id}, got {depot_id}"
            )
        depots.append(
            Depot(
                id=depot_id,
                x=float(parts[1]),
                y=float(parts[2]),
                opening_cost=float(parts[3]),
                capacity=int(parts[4]),
                max_vehicles=int(parts[5]),
            )
        )
    return tuple(depots)


def _parse_customer_section(it: Iterator[tuple[int, str]], m: int, n: int) -> tuple[Customer, ...]:
    ln_no, line = _next_nonblank(it, "expected CUSTOMER_SECTION after depot rows")
    if line != "CUSTOMER_SECTION":
        raise ValueError(f"line {ln_no}: expected CUSTOMER_SECTION, got {line!r}")

    customers: list[Customer] = []
    for expected_id in range(m + 1, m + n + 1):
        ln_no, line = _next_nonblank(it, f"expected {n} customer rows after CUSTOMER_SECTION")
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(
                f"line {ln_no}: customer row needs 4 fields (id x y demand), got {len(parts)}"
            )
        customer_id = int(parts[0])
        if customer_id != expected_id:
            raise ValueError(
                f"line {ln_no}: customer IDs must be sequential {m + 1}..{m + n}; "
                f"expected {expected_id}, got {customer_id}"
            )
        customers.append(
            Customer(
                id=customer_id,
                x=float(parts[1]),
                y=float(parts[2]),
                demand=int(parts[3]),
            )
        )
    return tuple(customers)


def _parse_optional_distance_section(
    it: Iterator[tuple[int, str]],
    distance_format: DistanceFormat,
    total_nodes: int,
) -> np.ndarray | None:
    ln_no, line = _next_nonblank(it, "expected DISTANCE_SECTION or EOF")
    if distance_format is DistanceFormat.COORDS:
        if line != "EOF":
            raise ValueError(f"line {ln_no}: COORDS instances end with EOF, got {line!r}")
        # Re-yield EOF so _expect_eof sees it — simplest is to just validate here.
        return None
    if line != "DISTANCE_SECTION":
        raise ValueError(
            f"line {ln_no}: FULL_MATRIX instances require DISTANCE_SECTION, got {line!r}"
        )

    matrix = np.zeros((total_nodes, total_nodes), dtype=np.float64)
    for row_idx in range(total_nodes):
        ln_no, line = _next_nonblank(it, f"expected {total_nodes} matrix rows")
        parts = line.split()
        if len(parts) != total_nodes:
            raise ValueError(
                f"line {ln_no}: distance row {row_idx} needs {total_nodes} values, got {len(parts)}"
            )
        matrix[row_idx] = [float(p) for p in parts]

    ln_no, line = _next_nonblank(it, "expected EOF after DISTANCE_SECTION")
    if line != "EOF":
        raise ValueError(f"line {ln_no}: expected EOF after matrix, got {line!r}")
    return matrix


def _expect_eof(it: Iterator[tuple[int, str]]) -> None:
    # COORDS path already consumed EOF; FULL_MATRIX path also consumed it.
    # Any further non-blank content is an error.
    for ln_no, line in it:
        if line:
            raise ValueError(f"line {ln_no}: unexpected content after EOF: {line!r}")


def _next_nonblank(it: Iterator[tuple[int, str]], context: str) -> tuple[int, str]:
    for ln_no, line in it:
        if line:
            return ln_no, line
    raise ValueError(f"unexpected end of file: {context}")


# ---------------------------------------------------------------------------
# Instance serialization
# ---------------------------------------------------------------------------


def _serialize_instance(inst: Instance) -> str:
    lines: list[str] = []
    lines.append(f"# seed={inst.seed}")
    lines.append(f"# generator_version={inst.generator_version}")
    if inst.osm_extract is not None:
        lines.append(f"# osm_extract={inst.osm_extract}")
    if inst.license_attribution is not None:
        lines.append(f"# license={inst.license_attribution}")

    lines.append(f"NAME : {inst.name}")
    lines.append(f"CUSTOMERS : {inst.n}")
    lines.append(f"DEPOTS : {inst.m}")
    lines.append(f"VEHICLE_CAPACITY : {inst.vehicle_capacity}")
    lines.append(f"ROUTE_FIXED_COST : {inst.route_fixed_cost:.2f}")
    lines.append(f"DISTANCE_FORMAT : {inst.distance_format.value}")

    lines.append("DEPOT_SECTION")
    for d in inst.depots:
        lines.append(
            f"{d.id} {d.x:.6f} {d.y:.6f} {d.opening_cost:.2f} {d.capacity} {d.max_vehicles}"
        )

    lines.append("CUSTOMER_SECTION")
    for c in inst.customers:
        lines.append(f"{c.id} {c.x:.6f} {c.y:.6f} {c.demand}")

    if inst.distance_format is DistanceFormat.FULL_MATRIX:
        if inst.distance_matrix is None:
            raise ValueError("FULL_MATRIX instance missing distance_matrix")
        total = inst.m + inst.n
        if inst.distance_matrix.shape != (total, total):
            raise ValueError(
                f"distance_matrix shape {inst.distance_matrix.shape} != expected ({total}, {total})"
            )
        lines.append("DISTANCE_SECTION")
        for row in inst.distance_matrix:
            lines.append(" ".join(f"{v:.1f}" for v in row))

    lines.append("EOF")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Solution parsing
# ---------------------------------------------------------------------------


def _parse_solution(text: str) -> Solution:
    it = _iter_lines(text)

    instance_name: str | None = None
    method_tag: str | None = None
    reported_cost: float | None = None
    declared_depots_opened: int | None = None
    declared_routes: int | None = None

    routes: list[Route] = []
    current_depot: int | None = None
    saw_eof = False

    for ln_no, line in it:
        if not line:
            continue
        if line.startswith("#"):
            parsed = _parse_comment(line)
            if parsed is None:
                continue
            key, value = parsed
            if key == "instance":
                instance_name = value
            elif key == "generator_version":
                method_tag = value
            continue

        if line == "EOF":
            saw_eof = True
            break

        if line.startswith("DEPOT "):
            current_depot = int(line[len("DEPOT ") :].strip())
            continue

        key, value = _parse_kv(line, ln_no)
        if key == "COST":
            reported_cost = float(value)
        elif key == "DEPOTS_OPENED":
            declared_depots_opened = int(value)
        elif key == "ROUTES":
            declared_routes = int(value)
        elif key == "ROUTE":
            if current_depot is None:
                raise ValueError(f"line {ln_no}: ROUTE line before any DEPOT block")
            tokens = value.split()
            if not tokens:
                raise ValueError(f"line {ln_no}: empty route is rejected (SPEC §2.2)")
            routes.append(Route(depot_id=current_depot, customers=tuple(int(t) for t in tokens)))
        else:
            raise ValueError(f"line {ln_no}: unknown solution key {key!r}")

    if not saw_eof:
        raise ValueError("missing EOF line")
    if instance_name is None:
        raise ValueError("missing '# instance=' header comment")
    if reported_cost is None:
        raise ValueError("missing COST line")

    actual_routes = len(routes)
    actual_depots_opened = len({r.depot_id for r in routes})
    if declared_routes is not None and declared_routes != actual_routes:
        raise ValueError(f"ROUTES declared {declared_routes} but found {actual_routes} ROUTE lines")
    if declared_depots_opened is not None and declared_depots_opened != actual_depots_opened:
        raise ValueError(
            f"DEPOTS_OPENED declared {declared_depots_opened} but found "
            f"{actual_depots_opened} distinct DEPOT blocks"
        )

    # Extra content after EOF: reject for symmetry with instance parser.
    for ln_no, line in it:
        if line:
            raise ValueError(f"line {ln_no}: unexpected content after EOF: {line!r}")

    return Solution(
        instance_name=instance_name,
        cost=reported_cost,
        routes=tuple(routes),
        method_tag=method_tag,
    )


# ---------------------------------------------------------------------------
# Solution serialization
# ---------------------------------------------------------------------------


def _serialize_solution(sol: Solution) -> str:
    lines: list[str] = []
    lines.append(f"# instance={sol.instance_name}")
    if sol.method_tag is not None:
        lines.append(f"# generator_version={sol.method_tag}")
    lines.append(f"COST : {sol.cost:.4f}")

    depot_order: list[int] = []
    by_depot: dict[int, list[Route]] = {}
    for r in sol.routes:
        if r.depot_id not in by_depot:
            depot_order.append(r.depot_id)
            by_depot[r.depot_id] = []
        by_depot[r.depot_id].append(r)

    lines.append(f"DEPOTS_OPENED : {len(depot_order)}")
    lines.append(f"ROUTES : {len(sol.routes)}")
    for depot_id in depot_order:
        lines.append(f"DEPOT {depot_id}")
        for r in by_depot[depot_id]:
            lines.append("ROUTE : " + " ".join(str(c) for c in r.customers))
    lines.append("EOF")
    return "\n".join(lines) + "\n"
