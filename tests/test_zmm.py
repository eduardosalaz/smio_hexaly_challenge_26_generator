"""Tests for ZMM polygon sampling and end-to-end FULL_MATRIX generation (SPEC §5.2, §7 m7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point

from smio_clrp.generator import InstanceConfig
from smio_clrp.instance import DistanceFormat
from smio_clrp.io import read_instance, write_instance
from smio_clrp.osrm import OSRMFixture
from smio_clrp.zmm import (
    INDUSTRIAL,
    RESIDENTIAL_COMMERCIAL,
    generate_zmm_instance,
    load_polygons,
    sample_points_from_polygons,
)

FIXTURES = Path(__file__).parent / "fixtures"
TOY_GEOJSON = FIXTURES / "zmm" / "toy.geojson"


def _zmm_config(**overrides: object) -> InstanceConfig:
    base: dict[str, object] = {
        "name": "zmm_toy",
        "n": 5,
        "m": 2,
        "vehicle_capacity": 50,
        "route_fixed_cost": 10.0,
        "rho_depot_target": 0.3,
        "rho_vehicle_target": 0.3,
        "demand_low": 1,
        "demand_high": 20,
        "opening_cost_low": 500.0,
        "opening_cost_high": 2000.0,
        "seed": 42,
    }
    base.update(overrides)
    return InstanceConfig(**base)  # type: ignore[arg-type]


def _asymmetric_fixture(size: int, seed: int = 123) -> OSRMFixture:
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(100.0, 5000.0, size=(size, size))
    np.fill_diagonal(matrix, 0.0)
    return OSRMFixture(matrix)


# ---------------------------------------------------------------------------
# load_polygons
# ---------------------------------------------------------------------------


def test_load_polygons_filters_residential_commercial() -> None:
    polygons = load_polygons(TOY_GEOJSON, RESIDENTIAL_COMMERCIAL)
    # 3 residential + 2 commercial features in the fixture.
    assert len(polygons) == 5


def test_load_polygons_filters_industrial() -> None:
    polygons = load_polygons(TOY_GEOJSON, INDUSTRIAL)
    assert len(polygons) == 2


def test_load_polygons_ignores_unmatched_landuse() -> None:
    # The fixture has a ``landuse=forest`` feature that must be excluded.
    polygons = load_polygons(TOY_GEOJSON, frozenset({"forest"}))
    assert len(polygons) == 1
    none = load_polygons(TOY_GEOJSON, frozenset({"water"}))
    assert none == []


# ---------------------------------------------------------------------------
# sample_points_from_polygons
# ---------------------------------------------------------------------------


def test_sampled_points_land_inside_polygons() -> None:
    polygons = load_polygons(TOY_GEOJSON, RESIDENTIAL_COMMERCIAL)
    rng = np.random.default_rng(0)
    pts = sample_points_from_polygons(rng, polygons, 50)
    assert pts.shape == (50, 2)
    for x, y in pts:
        assert any(p.contains(Point(x, y)) for p in polygons), (
            f"point ({x}, {y}) is not inside any residential/commercial polygon"
        )


def test_sampling_is_deterministic_for_fixed_seed() -> None:
    polygons = load_polygons(TOY_GEOJSON, INDUSTRIAL)
    a = sample_points_from_polygons(np.random.default_rng(7), polygons, 20)
    b = sample_points_from_polygons(np.random.default_rng(7), polygons, 20)
    assert np.array_equal(a, b)


def test_sampling_respects_area_weighting() -> None:
    polygons = load_polygons(TOY_GEOJSON, INDUSTRIAL)
    # Apodaca is 0.04 x 0.03 = 0.0012; Garcia is 0.02 x 0.02 = 0.0004.
    # Apodaca area is 3x larger so it should attract ~3x the samples.
    areas = np.array([p.area for p in polygons])
    larger_idx = int(np.argmax(areas))
    rng = np.random.default_rng(11)
    pts = sample_points_from_polygons(rng, polygons, 1000)
    counts = [sum(p.contains(Point(x, y)) for x, y in pts) for p in polygons]
    assert counts[larger_idx] > counts[1 - larger_idx], counts


def test_sampling_rejects_empty_polygon_list() -> None:
    with pytest.raises(ValueError, match="no polygons"):
        sample_points_from_polygons(np.random.default_rng(0), [], 5)


# ---------------------------------------------------------------------------
# generate_zmm_instance
# ---------------------------------------------------------------------------


def test_generate_zmm_produces_full_matrix_instance(tmp_path: Path) -> None:
    config = _zmm_config()
    fixture = _asymmetric_fixture(config.m + config.n)

    instance = generate_zmm_instance(
        config,
        osrm_client=fixture,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )

    assert instance.distance_format is DistanceFormat.FULL_MATRIX
    assert instance.m == config.m
    assert instance.n == config.n
    assert instance.osm_extract == "2026-04-20"
    assert instance.license_attribution == "ODbL"
    assert instance.distance_matrix is not None
    assert instance.distance_matrix.shape == (config.m + config.n, config.m + config.n)
    # Asymmetric input should produce asymmetric output.
    assert not np.allclose(instance.distance_matrix, instance.distance_matrix.T)


def test_generated_zmm_coords_are_utm_14n_meters() -> None:
    config = _zmm_config()
    fixture = _asymmetric_fixture(config.m + config.n)
    instance = generate_zmm_instance(
        config,
        osrm_client=fixture,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )
    # Monterrey area in UTM 14N roughly X in [300k, 500k], Y in [2.8M, 2.9M].
    for d in instance.depots:
        assert 300_000 < d.x < 500_000, f"depot {d.id} x={d.x} outside UTM 14N range"
        assert 2_800_000 < d.y < 2_900_000, f"depot {d.id} y={d.y} outside UTM 14N range"
    for c in instance.customers:
        assert 300_000 < c.x < 500_000
        assert 2_800_000 < c.y < 2_900_000


def test_generate_zmm_is_deterministic() -> None:
    config = _zmm_config(seed=5)
    fixture_a = _asymmetric_fixture(config.m + config.n)
    fixture_b = _asymmetric_fixture(config.m + config.n)

    a = generate_zmm_instance(
        config,
        osrm_client=fixture_a,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )
    b = generate_zmm_instance(
        config,
        osrm_client=fixture_b,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )
    assert a.depots == b.depots
    assert a.customers == b.customers
    assert np.array_equal(a.distance_matrix, b.distance_matrix)  # type: ignore[arg-type]


def test_generated_zmm_instance_roundtrips_byte_identical(tmp_path: Path) -> None:
    config = _zmm_config()
    fixture = _asymmetric_fixture(config.m + config.n)
    instance = generate_zmm_instance(
        config,
        osrm_client=fixture,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )

    out1 = tmp_path / "a.txt"
    out2 = tmp_path / "b.txt"
    write_instance(instance, out1)
    reread = read_instance(out1)
    write_instance(reread, out2)
    assert out2.read_bytes() == out1.read_bytes()


def test_generated_zmm_has_odbl_attribution_comment(tmp_path: Path) -> None:
    config = _zmm_config()
    fixture = _asymmetric_fixture(config.m + config.n)
    instance = generate_zmm_instance(
        config,
        osrm_client=fixture,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )
    out = tmp_path / "z.txt"
    write_instance(instance, out)
    assert b"# license=ODbL" in out.read_bytes()
    assert b"# osm_extract=2026-04-20" in out.read_bytes()


def test_generated_zmm_customers_land_in_residential_commercial() -> None:
    config = _zmm_config(n=20)
    fixture = _asymmetric_fixture(config.m + config.n)
    instance = generate_zmm_instance(
        config,
        osrm_client=fixture,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )
    # Reverse-project UTM back to lon/lat and check against polygons.
    from pyproj import Transformer

    to_wgs = Transformer.from_crs("EPSG:32614", "EPSG:4326", always_xy=True)
    rc_polygons = load_polygons(TOY_GEOJSON, RESIDENTIAL_COMMERCIAL)
    for c in instance.customers:
        lon, lat = to_wgs.transform(c.x, c.y)
        assert any(p.contains(Point(lon, lat)) for p in rc_polygons), (
            f"customer {c.id} at ({lon}, {lat}) is not inside a residential/commercial polygon"
        )


def test_generated_zmm_depots_land_in_industrial() -> None:
    config = _zmm_config()
    fixture = _asymmetric_fixture(config.m + config.n)
    instance = generate_zmm_instance(
        config,
        osrm_client=fixture,
        polygons_path=TOY_GEOJSON,
        generator_version="0.1.0",
        osm_extract="2026-04-20",
    )
    from pyproj import Transformer

    to_wgs = Transformer.from_crs("EPSG:32614", "EPSG:4326", always_xy=True)
    industrial = load_polygons(TOY_GEOJSON, INDUSTRIAL)
    for d in instance.depots:
        lon, lat = to_wgs.transform(d.x, d.y)
        assert any(p.contains(Point(lon, lat)) for p in industrial), (
            f"depot {d.id} at ({lon}, {lat}) is not inside an industrial polygon"
        )
