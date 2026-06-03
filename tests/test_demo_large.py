"""End-to-end test for large FULL_MATRIX generation via Haversine mock OSRM.

Validates that the full ZMM -> matrix -> instance pipeline works at
moderate scale without a real OSRM container. Uses a much smaller n
than ``demo_large_n1500`` to stay fast in CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mock_osrm  # noqa: E402

from smio_clrp.generator import InstanceConfig  # noqa: E402
from smio_clrp.instance import DistanceFormat  # noqa: E402
from smio_clrp.io import read_instance, write_instance  # noqa: E402
from smio_clrp.osrm import OSRMClient  # noqa: E402
from smio_clrp.zmm import generate_zmm_instance  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
TOY_GEOJSON = FIXTURES / "zmm" / "toy.geojson"


# ---------------------------------------------------------------------------
# HaversineMockOSRM unit tests
# ---------------------------------------------------------------------------


def test_mock_satisfies_osrm_client_protocol() -> None:
    assert isinstance(mock_osrm.HaversineMockOSRM(), OSRMClient)


def test_mock_produces_plausible_distances() -> None:
    client = mock_osrm.HaversineMockOSRM(seed=123)
    # Two points ~11 km apart (0.1 deg latitude).
    coords = np.array([[-100.30, 25.65], [-100.30, 25.75]], dtype=np.float64)
    matrix = client.table(coords)
    assert matrix.shape == (2, 2)
    # Straight-line ~ 11.1 km; with 1.35 winding factor ~ 15 km; +/-5% asymmetry.
    assert 13_000 < matrix[0, 1] < 17_000
    assert 13_000 < matrix[1, 0] < 17_000
    assert matrix[0, 0] == 0.0
    assert matrix[1, 1] == 0.0


def test_mock_is_deterministic() -> None:
    coords = np.array([[-100.3, 25.7], [-100.4, 25.7], [-100.3, 25.8]], dtype=np.float64)
    m1 = mock_osrm.HaversineMockOSRM(seed=7).table(coords)
    m2 = mock_osrm.HaversineMockOSRM(seed=7).table(coords)
    assert np.array_equal(m1, m2)


def test_mock_has_asymmetry() -> None:
    coords = np.array([[-100.3, 25.7], [-100.4, 25.8], [-100.2, 25.9]], dtype=np.float64)
    matrix = mock_osrm.HaversineMockOSRM(seed=3).table(coords)
    # Non-zero asymmetry_pct means matrix != matrix.T on off-diagonals.
    off_diag = matrix - np.diag(np.diag(matrix))
    assert not np.allclose(off_diag, off_diag.T)


def test_mock_rejects_wrong_coord_shape() -> None:
    import pytest

    client = mock_osrm.HaversineMockOSRM()
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        client.table(np.zeros((3, 3), dtype=np.float64))


# ---------------------------------------------------------------------------
# End-to-end pipeline test at moderate scale
# ---------------------------------------------------------------------------


def test_generate_full_matrix_instance_with_mock(tmp_path: Path) -> None:
    """Emit a n=200 FULL_MATRIX instance and round-trip through the io layer.

    Kept small for CI; see ``scripts/generate_demo.py`` + ``configs/demo-large.yaml``
    for n=500 and n=1500 generation runs.
    """
    config = InstanceConfig(
        name="demo_pipeline_n200",
        n=200,
        m=8,
        vehicle_capacity=60,
        route_fixed_cost=15.0,
        rho_depot_target=0.50,
        rho_vehicle_target=0.55,
        demand_low=1,
        demand_high=20,
        opening_cost_low=500.0,
        opening_cost_high=2000.0,
        seed=9999,
        distance_format="FULL_MATRIX",
        polygons_path=str(TOY_GEOJSON),
        osm_extract="2026-04-21",
        capacity_load_balanced=True,
    )

    client = mock_osrm.HaversineMockOSRM()
    instance = generate_zmm_instance(
        config,
        osrm_client=client,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-21",
    )

    assert instance.distance_format is DistanceFormat.FULL_MATRIX
    assert instance.m == 8
    assert instance.n == 200
    assert instance.distance_matrix is not None
    assert instance.distance_matrix.shape == (208, 208)
    assert instance.osm_extract == "2026-04-21"
    assert instance.license_attribution == "ODbL"

    # Matrix should be asymmetric (mock has 5% perturbation) and non-trivial.
    assert not np.allclose(instance.distance_matrix, instance.distance_matrix.T)
    # Diagonal is zero.
    assert np.all(np.diag(instance.distance_matrix) == 0.0)

    # Byte-identical round-trip through io layer.
    out = tmp_path / "demo.txt"
    write_instance(instance, out)
    reread = read_instance(out)
    out2 = tmp_path / "demo2.txt"
    write_instance(reread, out2)
    assert out.read_bytes() == out2.read_bytes()


def test_generated_full_matrix_is_verifier_feasible(tmp_path: Path) -> None:
    """Build a feasible solution from the screen's FFD routes, write it,
    and confirm the verifier accepts it. Closes the loop:
    generate -> emit -> parse -> verify."""
    from itertools import pairwise

    from smio_clrp.instance import Solution
    from smio_clrp.io import write_solution
    from smio_clrp.screen import run_screen
    from smio_clrp_verify import verify

    config = InstanceConfig(
        name="demo_verify_n150",
        n=150,
        m=6,
        vehicle_capacity=60,
        route_fixed_cost=12.0,
        rho_depot_target=0.45,
        rho_vehicle_target=0.50,
        demand_low=1,
        demand_high=18,
        opening_cost_low=500.0,
        opening_cost_high=1800.0,
        seed=2024,
        distance_format="FULL_MATRIX",
        polygons_path=str(TOY_GEOJSON),
        osm_extract="2026-04-21",
        capacity_load_balanced=True,
    )

    client = mock_osrm.HaversineMockOSRM()
    instance = generate_zmm_instance(
        config,
        osrm_client=client,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-21",
    )

    inst_path = tmp_path / "demo.txt"
    write_instance(instance, inst_path)

    # Build feasible solution from screen's FFD routes, using the FULL_MATRIX
    # for cost computation.
    screen_result = run_screen(instance)
    assert screen_result.passed
    matrix = instance.distance_matrix
    assert matrix is not None
    open_depots = {r.depot_id for r in screen_result.routes}
    cost = sum(instance.depots[d - 1].opening_cost for d in open_depots)
    cost += instance.route_fixed_cost * len(screen_result.routes)
    for r in screen_result.routes:
        path_nodes = [r.depot_id - 1] + [c - 1 for c in r.customers] + [r.depot_id - 1]
        for a, b in pairwise(path_nodes):
            cost += float(matrix[a, b])

    sol = Solution(
        instance_name=instance.name,
        cost=cost,
        routes=screen_result.routes,
        method_tag="screen-ffd",
    )
    sol_path = tmp_path / "demo.sol.txt"
    write_solution(sol, sol_path)

    result = verify(inst_path, sol_path)
    assert result.feasible, result.errors


def test_generated_large_instance_is_deterministic() -> None:
    """Same config + same mock seed = byte-identical instance."""
    config = InstanceConfig(
        name="determinism_check",
        n=100,
        m=5,
        vehicle_capacity=50,
        route_fixed_cost=10.0,
        rho_depot_target=0.40,
        rho_vehicle_target=0.40,
        demand_low=1,
        demand_high=15,
        opening_cost_low=500.0,
        opening_cost_high=1500.0,
        seed=100,
        distance_format="FULL_MATRIX",
        polygons_path=str(TOY_GEOJSON),
        osm_extract="2026-04-21",
        capacity_load_balanced=True,
    )
    a = generate_zmm_instance(
        config,
        osrm_client=mock_osrm.HaversineMockOSRM(seed=42),
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-21",
    )
    b = generate_zmm_instance(
        config,
        osrm_client=mock_osrm.HaversineMockOSRM(seed=42),
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-21",
    )
    assert a.depots == b.depots
    assert a.customers == b.customers
    assert np.array_equal(a.distance_matrix, b.distance_matrix)  # type: ignore[arg-type]
