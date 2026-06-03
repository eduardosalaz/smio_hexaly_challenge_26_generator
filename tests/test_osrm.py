"""Tests for the OSRM adapter (SPEC §5.3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from smio_clrp.osrm import (
    OSRMClient,
    OSRMContainer,
    OSRMFixture,
    _build_table_url,
    _parse_table_response,
)

FIXTURES = Path(__file__).parent / "fixtures" / "osrm"
TINY_FIXTURE = FIXTURES / "tiny.json"


# ---------------------------------------------------------------------------
# URL construction
# ---------------------------------------------------------------------------


def test_build_url_uses_six_decimal_coords() -> None:
    coords = np.array([[1.0, 2.0], [3.5, 4.25]], dtype=np.float64)
    url = _build_table_url("http://localhost:5000", "driving", coords)
    assert url == ("http://localhost:5000/table/v1/driving/1.000000,2.000000;3.500000,4.250000")


def test_build_url_strips_trailing_slash_on_base() -> None:
    coords = np.array([[1.0, 2.0]], dtype=np.float64)
    url = _build_table_url("http://localhost:5000/", "driving", coords)
    assert url == "http://localhost:5000/table/v1/driving/1.000000,2.000000"


def test_build_url_respects_profile() -> None:
    coords = np.array([[0.0, 0.0]], dtype=np.float64)
    url = _build_table_url("http://localhost:5000", "car", coords)
    assert "/table/v1/car/" in url


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def test_parse_happy_returns_matrix() -> None:
    data = {"code": "Ok", "distances": [[0.0, 100.0], [100.0, 0.0]]}
    matrix = _parse_table_response(data)
    assert matrix.shape == (2, 2)
    assert matrix[0, 1] == 100.0


def test_parse_rejects_error_code() -> None:
    with pytest.raises(RuntimeError, match="code='InvalidUrl'"):
        _parse_table_response({"code": "InvalidUrl", "message": "bad request"})


def test_parse_rejects_missing_distances() -> None:
    with pytest.raises(RuntimeError, match="missing 'distances'"):
        _parse_table_response({"code": "Ok"})


def test_parse_accepts_rectangular_matrix() -> None:
    # Rectangular sub-matrices arise from chunked OSRM Table queries
    # (sources/destinations params), so the parser must accept them.
    data = {"code": "Ok", "distances": [[0.0, 1.0, 2.0], [3.0, 0.0, 1.0]]}
    matrix = _parse_table_response(data)
    assert matrix.shape == (2, 3)


def test_parse_rejects_non_2d_matrix() -> None:
    data = {"code": "Ok", "distances": [0.0, 1.0, 2.0]}
    with pytest.raises(RuntimeError, match="2-D matrix"):
        _parse_table_response(data)


def test_parse_rejects_unreachable_pairs() -> None:
    # OSRM emits ``null`` for unreachable; JSON null → Python None → numpy nan.
    data = {"code": "Ok", "distances": [[0, None], [None, 0]]}
    with pytest.raises(RuntimeError, match="unreachable"):
        _parse_table_response(data)


# ---------------------------------------------------------------------------
# OSRMFixture
# ---------------------------------------------------------------------------


def test_fixture_loads_from_canned_json() -> None:
    fixture = OSRMFixture.from_json(TINY_FIXTURE)
    # Three points, any shape-matching coords work.
    coords = np.zeros((3, 2), dtype=np.float64)
    matrix = fixture.table(coords)
    assert matrix.shape == (3, 3)
    assert matrix[0, 1] == 1234.5
    assert matrix[1, 0] == 1200.3


def test_fixture_is_asymmetric() -> None:
    fixture = OSRMFixture.from_json(TINY_FIXTURE)
    matrix = fixture.table(np.zeros((3, 2), dtype=np.float64))
    assert not np.allclose(matrix, matrix.T), (
        "tiny.json should be intentionally asymmetric to exercise directional code paths"
    )


def test_fixture_returns_copy_not_reference() -> None:
    fixture = OSRMFixture.from_json(TINY_FIXTURE)
    m1 = fixture.table(np.zeros((3, 2), dtype=np.float64))
    m1[0, 1] = 999.0
    m2 = fixture.table(np.zeros((3, 2), dtype=np.float64))
    assert m2[0, 1] == 1234.5


def test_fixture_rejects_coord_count_mismatch() -> None:
    fixture = OSRMFixture.from_json(TINY_FIXTURE)
    with pytest.raises(ValueError, match="has 3 points"):
        fixture.table(np.zeros((4, 2), dtype=np.float64))


def test_fixture_from_json_rejects_error_response(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"code": "InvalidUrl"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid OSRM response"):
        OSRMFixture.from_json(bad)


def test_fixture_rejects_non_square_matrix_at_construction() -> None:
    with pytest.raises(ValueError, match="square"):
        OSRMFixture([[0.0, 1.0, 2.0], [3.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------
# OSRMContainer (via httpx.MockTransport — no real server)
# ---------------------------------------------------------------------------


def test_container_rejects_wrong_shape_coords() -> None:
    container = OSRMContainer()
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        container.table(np.zeros((3, 3), dtype=np.float64))


def test_container_chunks_when_above_max_points() -> None:
    """Container automatically issues multiple sub-matrix queries when
    ``len(coords) > max_points``. Each chunk uses ``sources=`` and
    ``destinations=`` params indexing into a deduplicated chunk-local
    coord list, so URL length stays bounded.
    """
    import httpx

    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        # Decode params; each request should carry sources= and destinations=
        # The chunk's matrix is len(sources) x len(destinations).
        params = dict(request.url.params.multi_items())
        sources = params["sources"].split(";")
        destinations = params["destinations"].split(";")
        # Return a fake matrix: cell (i, j) = float(int(sources[i]) * 100 + int(destinations[j]))
        # so we can verify chunk stitching positions later.
        sub = [[float(int(s) * 100 + int(d)) for d in destinations] for s in sources]
        return httpx.Response(200, json={"code": "Ok", "distances": sub})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        container = OSRMContainer(client=client, max_points=2)
        # 5 points -> chunks of size 2 -> 3 row chunks by 3 col chunks = 9 queries.
        coords = np.array([[float(i), float(i + 100)] for i in range(5)], dtype=np.float64)
        matrix = container.table(coords)

    assert matrix.shape == (5, 5)
    assert len(requests_seen) == 9


def test_container_chunked_matrix_dimensions_align() -> None:
    """The full matrix must have the right shape regardless of chunk grid."""
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params.multi_items())
        sources = params["sources"].split(";")
        destinations = params["destinations"].split(";")
        sub = [[1.0 for _ in destinations] for _ in sources]
        return httpx.Response(200, json={"code": "Ok", "distances": sub})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        container = OSRMContainer(client=client, max_points=3)
        coords = np.zeros((7, 2), dtype=np.float64)
        matrix = container.table(coords)
    assert matrix.shape == (7, 7)
    assert np.all(matrix == 1.0)


def test_container_end_to_end_with_mock_transport() -> None:
    import httpx

    captured_url: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_url.append(str(request.url))
        return httpx.Response(
            200,
            json={"code": "Ok", "distances": [[0.0, 141.4], [141.4, 0.0]]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        container = OSRMContainer(client=client)
        coords = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        matrix = container.table(coords)

    assert matrix.shape == (2, 2)
    assert matrix[0, 1] == 141.4
    assert len(captured_url) == 1
    assert "1.000000,2.000000;3.000000,4.000000" in captured_url[0]
    assert "annotations=distance" in captured_url[0]


def test_container_surfaces_http_error_status() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        container = OSRMContainer(client=client)
        with pytest.raises(httpx.HTTPStatusError):
            container.table(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64))


def test_container_surfaces_osrm_error_payload() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "NoRoute", "message": "no route"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        container = OSRMContainer(client=client)
        with pytest.raises(RuntimeError, match="code='NoRoute'"):
            container.table(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64))


# ---------------------------------------------------------------------------
# Protocol compliance
# ---------------------------------------------------------------------------


def test_fixture_satisfies_osrm_client_protocol() -> None:
    fixture = OSRMFixture.from_json(TINY_FIXTURE)
    assert isinstance(fixture, OSRMClient)


def test_container_satisfies_osrm_client_protocol() -> None:
    container = OSRMContainer()
    assert isinstance(container, OSRMClient)
