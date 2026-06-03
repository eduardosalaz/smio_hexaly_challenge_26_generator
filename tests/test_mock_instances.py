"""Tests for the public mock instance set (``configs/mock-2026.yaml``).

The mock set is what participants develop against before the official
instances are released. These tests guarantee that every mock entry:

- generates and passes the feasibility/triviality screen,
- round-trips byte-identically through the io layer,
- accepts a feasible solution under the standalone verifier.

The reference solution is built from the screen's own nearest-depot + FFD
routes (which respect Q, W_i, and V_i), so the check works for the tight and
asymmetric entries too, not just the loose ones. This solution is used only
to exercise the verifier end to end; it is never emitted as an artifact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from smio_clrp.distances import route_distance
from smio_clrp.generator import InstanceConfig, generate_instance, load_configs
from smio_clrp.instance import Instance, Solution
from smio_clrp.io import read_instance, write_instance, write_solution
from smio_clrp.screen import run_screen
from smio_clrp_verify import verify

REPO_ROOT = Path(__file__).parent.parent
MOCK_CFG = REPO_ROOT / "configs" / "mock-2026.yaml"


def _screen_reference_solution(inst: Instance) -> Solution:
    """A feasible solution taken from the screen's nearest-depot + FFD routes."""
    result = run_screen(inst)
    assert result.passed, f"{inst.name}: screen rejected: {result.reasons}"

    coords = np.array(
        [[d.x, d.y] for d in inst.depots] + [[c.x, c.y] for c in inst.customers],
        dtype=np.float64,
    )
    total_edge = 0.0
    for route in result.routes:
        depot_idx = route.depot_id - 1
        path = [depot_idx, *(cid - 1 for cid in route.customers), depot_idx]
        total_edge += route_distance(coords, path)

    open_depots = {route.depot_id for route in result.routes}
    opening_cost = sum(inst.depots[d - 1].opening_cost for d in open_depots)
    cost = opening_cost + inst.route_fixed_cost * len(result.routes) + total_edge
    return Solution(instance_name=inst.name, cost=cost, routes=result.routes)


def test_load_mock_configs() -> None:
    version, configs = load_configs(MOCK_CFG)
    assert version
    assert len(configs) >= 8, "mock set should span the regime axes"
    names = {cfg.name for cfg in configs}
    assert len(names) == len(configs), "instance names must be unique"
    # Regime coverage the mock set promises (SPEC §4.2 axes, mock-tuned).
    assert any("loose" in n for n in names)
    assert any("moderate" in n for n in names)
    assert any("tight" in n for n in names)
    assert any("asym" in n for n in names)


def test_mock_seeds_are_disjoint_from_samples() -> None:
    # Mock seeds live in a dedicated range so they cannot collide with the
    # sample configs (and, by the same disjointness discipline, the private
    # official set). Guards against an accidental seed-range overlap.
    _, configs = load_configs(MOCK_CFG)
    assert all(cfg.seed >= 7000 for cfg in configs)


def test_every_mock_instance_passes_verifier(tmp_path: Path) -> None:
    version, configs = load_configs(MOCK_CFG)
    for cfg in configs:
        inst = generate_instance(cfg, version)
        sol = _screen_reference_solution(inst)
        inst_path = tmp_path / f"{cfg.name}.txt"
        sol_path = tmp_path / f"{cfg.name}.sol.txt"
        write_instance(inst, inst_path)
        write_solution(sol, sol_path)
        result = verify(inst_path, sol_path)
        assert result.feasible, f"{cfg.name}: {result.errors}"


def test_mock_instances_roundtrip_byte_identical(tmp_path: Path) -> None:
    version, configs = load_configs(MOCK_CFG)
    for cfg in configs:
        inst = generate_instance(cfg, version)
        out1 = tmp_path / f"{cfg.name}.a.txt"
        write_instance(inst, out1)
        reread = read_instance(out1)
        out2 = tmp_path / f"{cfg.name}.b.txt"
        write_instance(reread, out2)
        assert out2.read_bytes() == out1.read_bytes(), cfg.name


def test_mock_config_entries_are_coords() -> None:
    # The shipped mock set is COORDS-only; the FULL_MATRIX/ZMM regime needs a
    # live OSRM container (see configs/sample-zmm.yaml).
    _, configs = load_configs(MOCK_CFG)
    assert all(isinstance(cfg, InstanceConfig) for cfg in configs)
    assert all(cfg.distance_format == "COORDS" for cfg in configs)
