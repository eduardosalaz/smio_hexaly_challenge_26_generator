"""End-to-end MIP -> verifier validation.

Solves a small fixture instance with the Gurobi MIP in
``scripts/mip_solve.py``, writes the solution via ``smio_clrp.io``, then
runs ``smio_clrp_verify``. Catches any disagreement between the two
(rounding mode, edge direction, cost formula).

Auto-skipped if ``gurobipy`` is not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("gurobipy")

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mip_solve  # noqa: E402

from smio_clrp.io import read_instance, read_solution, write_solution  # noqa: E402
from smio_clrp_verify import verify  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def test_mip_solution_for_tiny_coords_passes_verifier(tmp_path: Path) -> None:
    instance_path = FIXTURES / "instances/tiny_coords.txt"
    instance = read_instance(instance_path)

    solution = mip_solve.solve_clrp(instance, time_limit=30.0, output_flag=0)

    sol_path = tmp_path / "mip.sol.txt"
    write_solution(solution, sol_path)

    result = verify(instance_path, sol_path)
    assert result.feasible, result.errors
    assert result.recomputed_cost == pytest.approx(solution.cost, abs=1e-3)


def test_mip_finds_at_least_as_good_as_hand_written_solution() -> None:
    instance_path = FIXTURES / "instances/tiny_coords.txt"
    hand_path = FIXTURES / "solutions/tiny_coords.sol.txt"

    instance = read_instance(instance_path)
    hand = read_solution(hand_path)

    mip = mip_solve.solve_clrp(instance, time_limit=30.0)

    # Gurobi minimizes — its cost cannot exceed any feasible solution's cost.
    assert mip.cost <= hand.cost + 1e-4, (
        f"MIP cost {mip.cost} > hand-written {hand.cost}; either the hand fixture is "
        f"infeasible (caught elsewhere) or the MIP is misformulated"
    )
