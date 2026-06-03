"""Byte-identical round-trip tests for the instance and solution formats.

These tests defend the SPEC invariant (round-trip byte-identicality): files
emitted by the writer parse and re-emit identically. Hand-written fixtures live in
``tests/fixtures/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from smio_clrp.instance import DistanceFormat
from smio_clrp.io import (
    read_instance,
    read_solution,
    write_instance,
    write_solution,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "fixture",
    [
        "instances/tiny_coords.txt",
        "instances/tiny_full_matrix.txt",
    ],
)
def test_instance_roundtrip_byte_identical(tmp_path: Path, fixture: str) -> None:
    src = FIXTURES / fixture
    inst = read_instance(src)
    out = tmp_path / "out.txt"
    write_instance(inst, out)
    assert out.read_bytes() == src.read_bytes()


def test_solution_roundtrip_byte_identical(tmp_path: Path) -> None:
    src = FIXTURES / "solutions/tiny_coords.sol.txt"
    sol = read_solution(src)
    out = tmp_path / "out.sol.txt"
    write_solution(sol, out)
    assert out.read_bytes() == src.read_bytes()


def test_instance_uses_lf_line_endings(tmp_path: Path) -> None:
    src = FIXTURES / "instances/tiny_coords.txt"
    inst = read_instance(src)
    out = tmp_path / "out.txt"
    write_instance(inst, out)
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    assert not raw.startswith(b"\xef\xbb\xbf")


def test_coords_instance_fields() -> None:
    inst = read_instance(FIXTURES / "instances/tiny_coords.txt")
    assert inst.name == "tiny_coords"
    assert inst.m == 2
    assert inst.n == 5
    assert inst.vehicle_capacity == 50
    assert inst.route_fixed_cost == 10.0
    assert inst.distance_format is DistanceFormat.COORDS
    assert inst.seed == 42
    assert inst.generator_version == "0.1.0"
    assert inst.distance_matrix is None
    assert inst.osm_extract is None
    assert inst.license_attribution is None

    assert [d.id for d in inst.depots] == [1, 2]
    assert [c.id for c in inst.customers] == [3, 4, 5, 6, 7]
    assert inst.customers[0].demand == 10


def test_full_matrix_instance_fields() -> None:
    inst = read_instance(FIXTURES / "instances/tiny_full_matrix.txt")
    assert inst.distance_format is DistanceFormat.FULL_MATRIX
    assert inst.osm_extract == "2026-04-15"
    assert inst.license_attribution == "ODbL"
    assert inst.distance_matrix is not None
    assert inst.distance_matrix.shape == (5, 5)
    # Matrix is intentionally asymmetric (real road distances).
    assert inst.distance_matrix[0, 1] != inst.distance_matrix[1, 0]
    # Diagonal is zero.
    assert np.all(np.diag(inst.distance_matrix) == 0.0)


def test_solution_fields() -> None:
    sol = read_solution(FIXTURES / "solutions/tiny_coords.sol.txt")
    assert sol.instance_name == "tiny_coords"
    assert sol.cost == pytest.approx(2446.4)
    assert sol.depots_opened == 2
    assert len(sol.routes) == 2
    assert sol.routes[0].depot_id == 1
    assert sol.routes[0].customers == (3, 4, 5)
    assert sol.routes[1].depot_id == 2
    assert sol.routes[1].customers == (6, 7)


def test_rejects_bom(tmp_path: Path) -> None:
    src = FIXTURES / "instances/tiny_coords.txt"
    bad = tmp_path / "bom.txt"
    bad.write_bytes(b"\xef\xbb\xbf" + src.read_bytes())
    with pytest.raises(ValueError, match="BOM"):
        read_instance(bad)


def test_rejects_empty_route(tmp_path: Path) -> None:
    src = FIXTURES / "solutions/tiny_coords.sol.txt"
    text = src.read_text(encoding="utf-8").replace("ROUTE : 6 7\n", "ROUTE : \n")
    bad = tmp_path / "empty_route.sol.txt"
    bad.write_bytes(text.encode("utf-8"))
    with pytest.raises(ValueError, match="empty route"):
        read_solution(bad)


def test_rejects_full_matrix_without_osm_extract(tmp_path: Path) -> None:
    src = FIXTURES / "instances/tiny_full_matrix.txt"
    text = src.read_text(encoding="utf-8").replace("# osm_extract=2026-04-15\n", "")
    bad = tmp_path / "no_osm.txt"
    bad.write_bytes(text.encode("utf-8"))
    with pytest.raises(ValueError, match="osm_extract"):
        read_instance(bad)


def test_rejects_non_sequential_depot_ids(tmp_path: Path) -> None:
    src = FIXTURES / "instances/tiny_coords.txt"
    text = src.read_text(encoding="utf-8").replace(
        "2 900.000000 900.000000 600.00 200 3",
        "5 900.000000 900.000000 600.00 200 3",
    )
    bad = tmp_path / "bad_depot_id.txt"
    bad.write_bytes(text.encode("utf-8"))
    with pytest.raises(ValueError, match="depot IDs must be sequential"):
        read_instance(bad)


def test_rejects_declared_route_count_mismatch(tmp_path: Path) -> None:
    src = FIXTURES / "solutions/tiny_coords.sol.txt"
    text = src.read_text(encoding="utf-8").replace("ROUTES : 2", "ROUTES : 3")
    bad = tmp_path / "wrong_route_count.sol.txt"
    bad.write_bytes(text.encode("utf-8"))
    with pytest.raises(ValueError, match="ROUTES declared"):
        read_solution(bad)
