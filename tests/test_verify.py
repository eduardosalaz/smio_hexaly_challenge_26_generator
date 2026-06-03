"""Verifier tests covering each SPEC §3.2 failure mode plus happy-path cases.

Feasibility fixtures (``tiny_coords.sol.txt`` / ``tiny_full_matrix.sol.txt``)
are hand-authored and hand-computed; broken variants are generated in
``tmp_path`` by patching the feasible solution text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from smio_clrp_verify import COST_TOLERANCE, verify
from smio_clrp_verify.cli import main as cli_main

FIXTURES = Path(__file__).parent / "fixtures"
INSTANCE_COORDS = FIXTURES / "instances/tiny_coords.txt"
INSTANCE_MATRIX = FIXTURES / "instances/tiny_full_matrix.txt"
SOLUTION_COORDS = FIXTURES / "solutions/tiny_coords.sol.txt"
SOLUTION_MATRIX = FIXTURES / "solutions/tiny_full_matrix.sol.txt"


def _patch(src: Path, *substitutions: tuple[str, str]) -> bytes:
    text = src.read_text(encoding="utf-8")
    for old, new in substitutions:
        assert old in text, f"substring not found in source: {old!r}"
        text = text.replace(old, new, 1)
    return text.encode("utf-8")


# ---------------------------------------------------------------------------
# Happy path (both distance formats)
# ---------------------------------------------------------------------------


def test_happy_path_coords() -> None:
    result = verify(INSTANCE_COORDS, SOLUTION_COORDS)
    assert result.feasible, result.errors
    assert result.errors == []
    assert result.reported_cost == pytest.approx(2446.4)
    assert result.recomputed_cost == pytest.approx(2446.4)


def test_happy_path_full_matrix() -> None:
    result = verify(INSTANCE_MATRIX, SOLUTION_MATRIX)
    assert result.feasible, result.errors
    assert result.reported_cost == pytest.approx(2355.0)
    assert result.recomputed_cost == pytest.approx(2355.0)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 1: instance parse
# ---------------------------------------------------------------------------


def test_instance_file_not_found(tmp_path: Path) -> None:
    result = verify(tmp_path / "nope.txt", SOLUTION_COORDS)
    assert not result.feasible
    assert any("instance parse error" in e for e in result.errors)


def test_instance_malformed(tmp_path: Path) -> None:
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"this is not a CLRP instance\n")
    result = verify(bad, SOLUTION_COORDS)
    assert not result.feasible
    assert any("instance parse error" in e for e in result.errors)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 2: solution parse
# ---------------------------------------------------------------------------


def test_solution_file_not_found(tmp_path: Path) -> None:
    result = verify(INSTANCE_COORDS, tmp_path / "nope.sol.txt")
    assert not result.feasible
    assert any("solution parse error" in e for e in result.errors)


def test_solution_missing_cost(tmp_path: Path) -> None:
    bad = tmp_path / "no_cost.sol.txt"
    bad.write_bytes(b"# instance=tiny_coords\nDEPOTS_OPENED : 0\nROUTES : 0\nEOF\n")
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("solution parse error" in e for e in result.errors)


def test_solution_empty_route_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "empty.sol.txt"
    bad.write_bytes(_patch(SOLUTION_COORDS, ("ROUTE : 6 7\n", "ROUTE : \n")))
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("empty route" in e for e in result.errors)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 3: customer coverage
# ---------------------------------------------------------------------------


def test_customer_never_visited(tmp_path: Path) -> None:
    # Drop customer 7 by truncating the second route to just "6".
    bad = tmp_path / "missing_cust.sol.txt"
    bad.write_bytes(_patch(SOLUTION_COORDS, ("ROUTE : 6 7", "ROUTE : 6")))
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("never visited" in e and "7" in e for e in result.errors)


def test_customer_visited_twice(tmp_path: Path) -> None:
    bad = tmp_path / "dup_cust.sol.txt"
    bad.write_bytes(_patch(SOLUTION_COORDS, ("ROUTE : 3 4 5", "ROUTE : 3 4 5 7")))
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("visited more than once" in e and "7" in e for e in result.errors)


def test_customer_id_out_of_range(tmp_path: Path) -> None:
    # ID 99 is outside m+1..m+n (7). Declared ROUTES count stays consistent.
    bad = tmp_path / "oor_cust.sol.txt"
    bad.write_bytes(_patch(SOLUTION_COORDS, ("ROUTE : 6 7", "ROUTE : 6 99")))
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("not in range" in e and "99" in e for e in result.errors)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 4: depot id validity
# ---------------------------------------------------------------------------


def test_invalid_depot_id(tmp_path: Path) -> None:
    # m=2 depots, so DEPOT 9 is invalid. Reshape solution so both routes
    # live under a single (invalid) depot block to avoid stacking unrelated
    # errors.
    bad = tmp_path / "bad_depot.sol.txt"
    bad.write_bytes(
        _patch(
            SOLUTION_COORDS,
            ("DEPOT 1\nROUTE : 3 4 5\nDEPOT 2\nROUTE : 6 7\n", "DEPOT 9\nROUTE : 3 4 5 6 7\n"),
            ("DEPOTS_OPENED : 2", "DEPOTS_OPENED : 1"),
            ("ROUTES : 2", "ROUTES : 1"),
        )
    )
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("depot_id 9" in e and "1..2" in e for e in result.errors)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 5: route demand ≤ Q
# ---------------------------------------------------------------------------


def test_route_demand_exceeds_vehicle_capacity(tmp_path: Path) -> None:
    # Jam all 5 customers (demands 10+15+8+12+20 = 65) onto one route; Q = 50.
    bad = tmp_path / "overfull_route.sol.txt"
    bad.write_bytes(
        _patch(
            SOLUTION_COORDS,
            (
                "DEPOT 1\nROUTE : 3 4 5\nDEPOT 2\nROUTE : 6 7\n",
                "DEPOT 1\nROUTE : 3 4 5 6 7\n",
            ),
            ("DEPOTS_OPENED : 2", "DEPOTS_OPENED : 1"),
            ("ROUTES : 2", "ROUTES : 1"),
        )
    )
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("vehicle capacity Q=50" in e for e in result.errors)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 6: depot demand ≤ W_i
# ---------------------------------------------------------------------------


def test_depot_demand_exceeds_capacity(tmp_path: Path) -> None:
    # Build a custom tiny instance with W_1 = 10 so that even a single
    # customer's demand of 15 exceeds the depot capacity.
    inst = tmp_path / "tight_depot.txt"
    inst.write_bytes(
        b"""# seed=1
# generator_version=0.1.0
NAME : tight_depot
CUSTOMERS : 2
DEPOTS : 1
VEHICLE_CAPACITY : 100
ROUTE_FIXED_COST : 0.00
DISTANCE_FORMAT : COORDS
DEPOT_SECTION
1 0.000000 0.000000 0.00 10 5
CUSTOMER_SECTION
2 10.000000 0.000000 15
3 20.000000 0.000000 5
EOF
"""
    )
    sol = tmp_path / "tight_depot.sol.txt"
    sol.write_bytes(
        b"""# instance=tight_depot
COST : 60.0000
DEPOTS_OPENED : 1
ROUTES : 1
DEPOT 1
ROUTE : 2 3
EOF
"""
    )
    result = verify(inst, sol)
    assert not result.feasible
    assert any("depot 1 total assigned demand 20" in e and "W_i=10" in e for e in result.errors)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 7: depot route count ≤ V_i
# ---------------------------------------------------------------------------


def test_depot_route_count_exceeds_vehicle_limit(tmp_path: Path) -> None:
    inst = tmp_path / "tight_vehicles.txt"
    inst.write_bytes(
        b"""# seed=1
# generator_version=0.1.0
NAME : tight_vehicles
CUSTOMERS : 2
DEPOTS : 1
VEHICLE_CAPACITY : 100
ROUTE_FIXED_COST : 0.00
DISTANCE_FORMAT : COORDS
DEPOT_SECTION
1 0.000000 0.000000 0.00 100 1
CUSTOMER_SECTION
2 10.000000 0.000000 5
3 20.000000 0.000000 5
EOF
"""
    )
    sol = tmp_path / "tight_vehicles.sol.txt"
    sol.write_bytes(
        b"""# instance=tight_vehicles
COST : 60.0000
DEPOTS_OPENED : 1
ROUTES : 2
DEPOT 1
ROUTE : 2
ROUTE : 3
EOF
"""
    )
    result = verify(inst, sol)
    assert not result.feasible
    assert any("2 routes, exceeds V_i=1" in e for e in result.errors)


# ---------------------------------------------------------------------------
# SPEC §3.2 check 8: cost tolerance
# ---------------------------------------------------------------------------


def test_cost_mismatch_outside_tolerance(tmp_path: Path) -> None:
    bad = tmp_path / "wrong_cost.sol.txt"
    bad.write_bytes(_patch(SOLUTION_COORDS, ("COST : 2446.4000", "COST : 9999.0000")))
    result = verify(INSTANCE_COORDS, bad)
    assert not result.feasible
    assert any("reported cost" in e and "differs from recomputed" in e for e in result.errors)


def test_cost_within_tolerance_is_feasible(tmp_path: Path) -> None:
    # Nudge reported cost by less than COST_TOLERANCE — should still pass.
    nudge = COST_TOLERANCE / 2
    bad = tmp_path / "nudged.sol.txt"
    bad.write_bytes(_patch(SOLUTION_COORDS, ("COST : 2446.4000", f"COST : {2446.4 + nudge:.6f}")))
    result = verify(INSTANCE_COORDS, bad)
    assert result.feasible, result.errors


# ---------------------------------------------------------------------------
# FULL_MATRIX directionality (SPEC §3.3: verifier does not symmetrize)
# ---------------------------------------------------------------------------


def test_full_matrix_respects_edge_direction(tmp_path: Path) -> None:
    # 1 depot, 2 customers. Matrix is deliberately asymmetric in every
    # off-diagonal cell. The forward route (2 then 3) and reverse route
    # (3 then 2) produce different costs; both must verify against their
    # own direction-specific recomputation.
    #
    # Forward  d1→c2→c3→d1:  d[0,1] + d[1,2] + d[2,0] = 100 + 250 + 350 = 700
    # Reverse  d1→c3→c2→d1:  d[0,2] + d[2,1] + d[1,0] = 300 + 275 + 150 = 725
    inst_text = (
        "# seed=1\n"
        "# generator_version=0.1.0\n"
        "# osm_extract=2026-04-15\n"
        "NAME : asym_direction\n"
        "CUSTOMERS : 2\n"
        "DEPOTS : 1\n"
        "VEHICLE_CAPACITY : 100\n"
        "ROUTE_FIXED_COST : 0.00\n"
        "DISTANCE_FORMAT : FULL_MATRIX\n"
        "DEPOT_SECTION\n"
        "1 0.000000 0.000000 0.00 100 2\n"
        "CUSTOMER_SECTION\n"
        "2 10.000000 0.000000 10\n"
        "3 20.000000 0.000000 10\n"
        "DISTANCE_SECTION\n"
        "0.0 100.0 300.0\n"
        "150.0 0.0 250.0\n"
        "350.0 275.0 0.0\n"
        "EOF\n"
    )
    inst = tmp_path / "asym.txt"
    inst.write_bytes(inst_text.encode("utf-8"))

    forward = tmp_path / "forward.sol.txt"
    forward.write_bytes(
        b"""# instance=asym_direction
COST : 700.0000
DEPOTS_OPENED : 1
ROUTES : 1
DEPOT 1
ROUTE : 2 3
EOF
"""
    )
    reverse = tmp_path / "reverse.sol.txt"
    reverse.write_bytes(
        b"""# instance=asym_direction
COST : 725.0000
DEPOTS_OPENED : 1
ROUTES : 1
DEPOT 1
ROUTE : 3 2
EOF
"""
    )

    assert verify(inst, forward).feasible
    assert verify(inst, reverse).feasible

    # Swapping the COSTs must fail — this is what would happen if the
    # verifier silently symmetrized edges.
    swapped_forward = tmp_path / "swapped_forward.sol.txt"
    swapped_forward.write_bytes(
        b"""# instance=asym_direction
COST : 725.0000
DEPOTS_OPENED : 1
ROUTES : 1
DEPOT 1
ROUTE : 2 3
EOF
"""
    )
    assert not verify(inst, swapped_forward).feasible


# ---------------------------------------------------------------------------
# CLI behavior
# ---------------------------------------------------------------------------


def test_cli_exit_zero_on_feasible(capsys: pytest.CaptureFixture[str]) -> None:
    ec = cli_main([str(INSTANCE_COORDS), str(SOLUTION_COORDS)])
    assert ec == 0
    out = capsys.readouterr()
    assert "OK" in out.out
    assert "2446.4000" in out.out


def test_cli_exit_one_on_infeasible(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.sol.txt"
    bad.write_bytes(_patch(SOLUTION_COORDS, ("COST : 2446.4000", "COST : 9999.0000")))
    ec = cli_main([str(INSTANCE_COORDS), str(bad)])
    assert ec == 1
    out = capsys.readouterr()
    assert "INFEASIBLE" in out.err


def test_cli_exit_one_on_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ec = cli_main([str(tmp_path / "nope.txt"), str(SOLUTION_COORDS)])
    assert ec == 1
    out = capsys.readouterr()
    assert "INFEASIBLE" in out.err
    assert any("parse error" in line for line in out.err.splitlines())
