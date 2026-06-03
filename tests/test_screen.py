"""Feasibility/triviality screen tests (SPEC §5.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from smio_clrp.generator import InstanceConfig, generate_instance, load_configs
from smio_clrp.instance import Customer, Depot, DistanceFormat, Instance
from smio_clrp.screen import ScreenRejection, run_screen

REPO_ROOT = Path(__file__).parent.parent
SAMPLE_CFG = REPO_ROOT / "configs" / "sample.yaml"


def _make_config(**overrides: Any) -> InstanceConfig:
    base = {
        "name": "test_instance",
        "n": 100,
        "m": 5,
        "vehicle_capacity": 50,
        "route_fixed_cost": 10.0,
        "rho_depot_target": 0.3,
        "rho_vehicle_target": 0.3,
        "demand_low": 1,
        "demand_high": 20,
        "opening_cost_low": 200.0,
        "opening_cost_high": 1000.0,
        "seed": 42,
    }
    base.update(overrides)
    return InstanceConfig(**base)  # type: ignore[arg-type]


def _manual_instance(
    *,
    depots: list[tuple[float, float, int, int]],  # (x, y, W, V)
    customers: list[tuple[float, float, int]],  # (x, y, demand)
    vehicle_capacity: int,
    route_fixed_cost: float = 10.0,
    opening_cost: float = 100.0,
    name: str = "manual",
) -> Instance:
    m = len(depots)
    depot_objs = tuple(
        Depot(
            id=i + 1,
            x=x,
            y=y,
            opening_cost=opening_cost,
            capacity=W,
            max_vehicles=V,
        )
        for i, (x, y, W, V) in enumerate(depots)
    )
    customer_objs = tuple(
        Customer(id=m + j + 1, x=x, y=y, demand=demand)
        for j, (x, y, demand) in enumerate(customers)
    )
    return Instance(
        name=name,
        depots=depot_objs,
        customers=customer_objs,
        vehicle_capacity=vehicle_capacity,
        route_fixed_cost=route_fixed_cost,
        distance_format=DistanceFormat.COORDS,
        seed=0,
        generator_version="test",
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_screen_passes_on_loose_generated_instance() -> None:
    cfg = _make_config()
    inst = generate_instance(cfg, "0.1.0", run_screen_check=False)
    result = run_screen(inst)
    assert result.passed, result.reasons


def test_every_sample_instance_passes_screen() -> None:
    version, configs = load_configs(SAMPLE_CFG)
    for cfg in configs:
        inst = generate_instance(cfg, version, run_screen_check=False)
        result = run_screen(inst)
        assert result.passed, f"{cfg.name}: {result.reasons}"


# ---------------------------------------------------------------------------
# Feasibility rejections
# ---------------------------------------------------------------------------


def test_screen_rejects_when_depot_capacity_exceeded() -> None:
    # 1 depot with W=5; 2 customers each demand=5 → total 10 > 5.
    inst = _manual_instance(
        depots=[(0.0, 0.0, 5, 10)],
        customers=[(1.0, 0.0, 5), (2.0, 0.0, 5)],
        vehicle_capacity=10,
    )
    result = run_screen(inst)
    assert not result.passed
    assert not result.feasible
    assert any("W_i=5" in r for r in result.reasons)


def test_screen_rejects_when_vehicle_limit_exceeded() -> None:
    # 1 depot with V=1, Q=10. Three customers demand=5 each → FFD needs 2 routes.
    inst = _manual_instance(
        depots=[(0.0, 0.0, 100, 1)],
        customers=[(1.0, 0.0, 5), (2.0, 0.0, 5), (3.0, 0.0, 5)],
        vehicle_capacity=10,
    )
    result = run_screen(inst)
    assert not result.passed
    assert not result.feasible
    assert any("V_i=1" in r for r in result.reasons)


def test_screen_rejects_when_customer_demand_exceeds_vehicle_capacity() -> None:
    inst = _manual_instance(
        depots=[(0.0, 0.0, 100, 10)],
        customers=[(1.0, 0.0, 50)],
        vehicle_capacity=20,
    )
    result = run_screen(inst)
    assert not result.passed
    assert not result.feasible
    assert any("demand > Q=20" in r for r in result.reasons)


# ---------------------------------------------------------------------------
# Triviality
# ---------------------------------------------------------------------------


def test_screen_marks_trivial_when_q_forces_one_customer_per_route() -> None:
    # Every pairwise demand sum exceeds Q=10, so FFD puts each customer alone.
    inst = _manual_instance(
        depots=[(0.0, 0.0, 100, 10)],
        customers=[(1.0, 0.0, 6), (2.0, 0.0, 7), (3.0, 0.0, 8)],
        vehicle_capacity=10,
    )
    result = run_screen(inst)
    assert not result.passed
    assert result.feasible  # capacities are fine
    assert not result.non_trivial
    assert any("trivial" in r for r in result.reasons)


# ---------------------------------------------------------------------------
# Nearest-depot determinism
# ---------------------------------------------------------------------------


def test_nearest_depot_assignment_tie_breaks_to_lower_id() -> None:
    # Two depots equidistant from one customer; the lower-ID depot must win.
    inst = _manual_instance(
        depots=[(0.0, 0.0, 100, 10), (10.0, 10.0, 100, 10)],
        customers=[(5.0, 5.0, 5)],
        vehicle_capacity=10,
    )
    result = run_screen(inst)
    assert result.feasible
    # Assignment lists follow 0-based depot order.
    assert result.assignments == ((3,), ())


def test_run_screen_is_deterministic() -> None:
    cfg = _make_config(seed=13)
    inst = generate_instance(cfg, "0.1.0", run_screen_check=False)
    a = run_screen(inst)
    b = run_screen(inst)
    assert a.routes == b.routes
    assert a.assignments == b.assignments


# ---------------------------------------------------------------------------
# generate_instance integration
# ---------------------------------------------------------------------------


def test_generate_instance_raises_screen_rejection_on_tight_config() -> None:
    # rho_vehicle=0.9 forces tight V_i under uniform placement; n/m with
    # concentration typically makes FFD need more routes than V_i allows.
    cfg = _make_config(rho_vehicle_target=0.9)
    with pytest.raises(ScreenRejection) as exc_info:
        generate_instance(cfg, "0.1.0")
    assert exc_info.value.instance_name == cfg.name
    assert exc_info.value.result.reasons


def test_generate_instance_bypass_returns_instance() -> None:
    cfg = _make_config(rho_vehicle_target=0.9)
    inst = generate_instance(cfg, "0.1.0", run_screen_check=False)
    assert inst.n == cfg.n
    # And we can still run the screen manually.
    result = run_screen(inst)
    assert not result.passed


# ---------------------------------------------------------------------------
# CLI rejection handling
# ---------------------------------------------------------------------------


def test_cli_reports_rejection_and_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Build a one-entry YAML that is guaranteed to fail the screen.
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_bytes(
        b"""generator_version: "0.1.0"
instances:
  - name: bad_tight
    n: 200
    m: 10
    vehicle_capacity: 50
    route_fixed_cost: 10.0
    rho_depot_target: 0.95
    rho_vehicle_target: 0.95
    demand_range: [1, 20]
    opening_cost_range: [200.0, 1000.0]
    seed: 77
"""
    )
    from smio_clrp.cli import main as gen_cli

    rc = gen_cli(["--config", str(bad_config), "--out", str(tmp_path / "out")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "REJECTED bad_tight" in err
