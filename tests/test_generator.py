"""Tests for the synthetic COORDS generator (SPEC §7 milestone 4).

Covers:
- Structural correctness (IDs, bounds, demand range)
- Determinism (same seed → identical Instance; different seeds differ)
- Round-trip byte-identicality through the io layer
- rho_depot and rho_vehicle hit their targets exactly (post shortfall correction)
- Every instance in ``configs/sample.yaml`` passes the verifier against a
  round-robin + first-fit trivial reference solution
- CLI writes .txt files deterministically
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smio_clrp.cli import main as gen_cli
from smio_clrp.distances import route_distance
from smio_clrp.generator import InstanceConfig, generate_instance, load_configs
from smio_clrp.instance import DistanceFormat, Instance, Route, Solution
from smio_clrp.io import read_instance, write_instance, write_solution
from smio_clrp_verify import verify

REPO_ROOT = Path(__file__).parent.parent
SAMPLE_CFG = REPO_ROOT / "configs" / "sample.yaml"


def _make_config(**overrides: Any) -> InstanceConfig:
    base = {
        "name": "test_instance",
        "n": 100,
        "m": 5,
        "vehicle_capacity": 50,
        "route_fixed_cost": 10.0,
        "rho_depot_target": 0.4,
        "rho_vehicle_target": 0.4,
        "demand_low": 1,
        "demand_high": 20,
        "opening_cost_low": 200.0,
        "opening_cost_high": 1000.0,
        "seed": 42,
    }
    base.update(overrides)
    return InstanceConfig(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Structural correctness
# ---------------------------------------------------------------------------


def test_generate_instance_has_valid_structure() -> None:
    cfg = _make_config()
    inst = generate_instance(cfg, generator_version="0.1.0")
    assert inst.name == cfg.name
    assert inst.n == cfg.n
    assert inst.m == cfg.m
    assert inst.vehicle_capacity == cfg.vehicle_capacity
    assert inst.route_fixed_cost == cfg.route_fixed_cost
    assert inst.distance_format is DistanceFormat.COORDS
    assert inst.seed == cfg.seed
    assert inst.distance_matrix is None

    assert [d.id for d in inst.depots] == list(range(1, cfg.m + 1))
    assert [c.id for c in inst.customers] == list(range(cfg.m + 1, cfg.m + cfg.n + 1))

    for d in inst.depots:
        assert 0.0 <= d.x <= 1000.0
        assert 0.0 <= d.y <= 1000.0
        assert d.capacity >= 1
        assert d.max_vehicles >= 1
        assert d.opening_cost >= 0.0

    for c in inst.customers:
        assert 0.0 <= c.x <= 1000.0
        assert 0.0 <= c.y <= 1000.0
        assert cfg.demand_low <= c.demand <= cfg.demand_high


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_generate_instance_is_deterministic() -> None:
    cfg = _make_config(seed=7)
    a = generate_instance(cfg, "0.1.0")
    b = generate_instance(cfg, "0.1.0")
    assert a.depots == b.depots
    assert a.customers == b.customers


def test_different_seeds_produce_different_instances() -> None:
    a = generate_instance(_make_config(seed=1), "0.1.0")
    b = generate_instance(_make_config(seed=2), "0.1.0")
    assert a.customers != b.customers


def test_generated_instance_roundtrips_byte_identical(tmp_path: Path) -> None:
    cfg = _make_config()
    inst = generate_instance(cfg, "0.1.0")
    out1 = tmp_path / "a.txt"
    out2 = tmp_path / "b.txt"
    write_instance(inst, out1)
    write_instance(inst, out2)
    assert out1.read_bytes() == out2.read_bytes()

    reread = read_instance(out1)
    out3 = tmp_path / "c.txt"
    write_instance(reread, out3)
    assert out3.read_bytes() == out1.read_bytes()


# ---------------------------------------------------------------------------
# rho targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rho", [0.3, 0.5, 0.8])
def test_rho_depot_hits_target(rho: float) -> None:
    # Isolates capacity sampling; bypasses the screen because tight rho under
    # uniform depot placement concentrates customers too much for FFD.
    cfg = _make_config(rho_depot_target=rho)
    inst = generate_instance(cfg, "0.1.0", run_screen_check=False)
    demand_sum = sum(c.demand for c in inst.customers)
    depot_capacity_sum = sum(d.capacity for d in inst.depots)
    achieved = demand_sum / depot_capacity_sum
    assert abs(achieved - rho) < 0.02


@pytest.mark.parametrize("rho", [0.3, 0.5, 0.7])
def test_rho_vehicle_hits_target(rho: float) -> None:
    # See rho_depot test comment.
    cfg = _make_config(rho_vehicle_target=rho)
    inst = generate_instance(cfg, "0.1.0", run_screen_check=False)
    demand_sum = sum(c.demand for c in inst.customers)
    vehicle_total = sum(d.max_vehicles for d in inst.depots) * inst.vehicle_capacity
    achieved = demand_sum / vehicle_total
    assert abs(achieved - rho) < 0.05


# ---------------------------------------------------------------------------
# Verifier: every generated instance in sample.yaml accepts a trivial solution
# ---------------------------------------------------------------------------


def _round_robin_first_fit_solution(inst: Instance) -> Solution:
    """Round-robin customers across depots, then first-fit pack into routes."""
    coords = np.array(
        [[d.x, d.y] for d in inst.depots] + [[c.x, c.y] for c in inst.customers],
        dtype=np.float64,
    )

    per_depot: list[list] = [[] for _ in range(inst.m)]
    for i, cust in enumerate(inst.customers):
        per_depot[i % inst.m].append(cust)

    routes: list[Route] = []
    total_edge_distance = 0.0
    for depot_idx, cust_list in enumerate(per_depot):
        depot_id = depot_idx + 1
        current: list = []
        current_load = 0
        for cust in cust_list:
            if current and current_load + cust.demand > inst.vehicle_capacity:
                route, dist = _close_route(depot_idx, depot_id, current, coords)
                routes.append(route)
                total_edge_distance += dist
                current = []
                current_load = 0
            current.append(cust)
            current_load += cust.demand
        if current:
            route, dist = _close_route(depot_idx, depot_id, current, coords)
            routes.append(route)
            total_edge_distance += dist

    open_depots = {r.depot_id for r in routes}
    opening_cost_sum = sum(inst.depots[d - 1].opening_cost for d in open_depots)
    cost = opening_cost_sum + inst.route_fixed_cost * len(routes) + total_edge_distance
    return Solution(instance_name=inst.name, cost=cost, routes=tuple(routes))


def _close_route(
    depot_idx: int, depot_id: int, customers: list, coords: np.ndarray
) -> tuple[Route, float]:
    path = [depot_idx] + [c.id - 1 for c in customers] + [depot_idx]
    distance = route_distance(coords, path)
    route = Route(depot_id=depot_id, customers=tuple(c.id for c in customers))
    return route, distance


def test_load_sample_configs() -> None:
    version, configs = load_configs(SAMPLE_CFG)
    assert version
    assert 3 <= len(configs) <= 5
    names = {cfg.name for cfg in configs}
    assert len(names) == len(configs), "instance names must be unique"


def test_every_sample_instance_passes_verifier(tmp_path: Path) -> None:
    version, configs = load_configs(SAMPLE_CFG)
    for cfg in configs:
        inst = generate_instance(cfg, version)
        sol = _round_robin_first_fit_solution(inst)
        inst_path = tmp_path / f"{cfg.name}.txt"
        sol_path = tmp_path / f"{cfg.name}.sol.txt"
        write_instance(inst, inst_path)
        write_solution(sol, sol_path)
        result = verify(inst_path, sol_path)
        assert result.feasible, f"{cfg.name}: {result.errors}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_emits_all_sample_instances(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = gen_cli(["--config", str(SAMPLE_CFG), "--out", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    _, configs = load_configs(SAMPLE_CFG)
    for cfg in configs:
        p = tmp_path / f"{cfg.name}.txt"
        assert p.exists()
        assert f"wrote {p}" in out


def test_cli_seed_base_shifts_output(tmp_path: Path) -> None:
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    rc_a = gen_cli(["--config", str(SAMPLE_CFG), "--out", str(out_a), "--seed-base", "0"])
    rc_b = gen_cli(["--config", str(SAMPLE_CFG), "--out", str(out_b), "--seed-base", "1000"])
    assert rc_a == 0 and rc_b == 0

    _, configs = load_configs(SAMPLE_CFG)
    cfg = configs[0]
    a_bytes = (out_a / f"{cfg.name}.txt").read_bytes()
    b_bytes = (out_b / f"{cfg.name}.txt").read_bytes()
    assert a_bytes != b_bytes


def test_cli_is_idempotent(tmp_path: Path) -> None:
    out1 = tmp_path / "one"
    out2 = tmp_path / "two"
    gen_cli(["--config", str(SAMPLE_CFG), "--out", str(out1)])
    gen_cli(["--config", str(SAMPLE_CFG), "--out", str(out2)])
    _, configs = load_configs(SAMPLE_CFG)
    for cfg in configs:
        assert (out1 / f"{cfg.name}.txt").read_bytes() == (out2 / f"{cfg.name}.txt").read_bytes()


def test_dataclass_replace_preserves_determinism() -> None:
    # Regression guard for the CLI's seed shifting via dataclasses.replace.
    cfg = _make_config(seed=5)
    direct = generate_instance(cfg, "0.1.0")
    replaced = generate_instance(dataclasses.replace(cfg, seed=5), "0.1.0")
    assert direct.customers == replaced.customers
