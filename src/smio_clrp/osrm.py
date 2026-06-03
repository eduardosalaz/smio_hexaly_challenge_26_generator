"""OSRM client adapter for road-distance queries.

SPEC §5.2-5.3: Large-scale instances use real Monterrey road distances
obtained from a self-hosted OSRM container. The generator only needs the
Table service — a full ``(m + n) x (m + n)`` matrix of road distances in
meters.

Two implementations:

- :class:`OSRMContainer` — production. Talks HTTP to an ``osrm-routed``
  server (default ``http://localhost:5000``). Requires the ``generator``
  extra (``httpx``). See README section "Producing large-scale instances"
  for the Docker setup. Chunks large requests into rectangular
  sub-matrices to stay under typical URL-length limits.

- :class:`OSRMFixture` — tests. Returns a pre-canned matrix regardless of
  the submitted coordinates. Load from a JSON file matching OSRM's real
  response format via :meth:`OSRMFixture.from_json`.

Coordinates are ``(lon, lat)`` in OSRM's convention. Distances are
meters, unrounded — SPEC §5.2 keeps rounding at file emission time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

__all__ = [
    "OSRMClient",
    "OSRMContainer",
    "OSRMFixture",
]


@runtime_checkable
class OSRMClient(Protocol):
    """Returns the full road-distance matrix (meters) between N points."""

    def table(self, coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...


# ---------------------------------------------------------------------------
# Pure helpers (testable without a running server)
# ---------------------------------------------------------------------------


def _build_table_url(base_url: str, profile: str, coords: npt.NDArray[np.float64]) -> str:
    coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in coords)
    return f"{base_url.rstrip('/')}/table/v1/{profile}/{coord_str}"


def _parse_table_response(data: dict[str, Any]) -> npt.NDArray[np.float64]:
    code = data.get("code")
    if code != "Ok":
        message = data.get("message", "")
        raise RuntimeError(f"OSRM table error: code={code!r} message={message!r}")
    distances = data.get("distances")
    if distances is None:
        raise RuntimeError("OSRM table response missing 'distances' field")
    matrix = np.asarray(distances, dtype=np.float64)
    if matrix.ndim != 2:
        raise RuntimeError(f"OSRM table expected 2-D matrix, got shape {matrix.shape}")
    if np.any(np.isnan(matrix)):
        nan_pairs = np.argwhere(np.isnan(matrix))
        sample = nan_pairs[: min(5, len(nan_pairs))].tolist()
        raise RuntimeError(
            f"OSRM returned unreachable pairs (nan) at indices {sample} "
            f"({len(nan_pairs)} total); the extract likely has a disconnected region"
        )
    return matrix


# ---------------------------------------------------------------------------
# Fixture implementation (tests, no Docker required)
# ---------------------------------------------------------------------------


class OSRMFixture:
    """Canned OSRM Table response for deterministic tests."""

    def __init__(self, matrix: npt.NDArray[np.float64] | list[list[float]]) -> None:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"OSRMFixture matrix must be square, got {arr.shape}")
        self._matrix = arr

    @classmethod
    def from_json(cls, path: Path | str) -> OSRMFixture:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("code") != "Ok":
            raise ValueError(f"fixture is not a valid OSRM response: code={data.get('code')!r}")
        return cls(data["distances"])

    def table(self, coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        arr = np.asarray(coords)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"coords must be (N, 2), got shape {arr.shape}")
        if arr.shape[0] != self._matrix.shape[0]:
            raise ValueError(
                f"OSRMFixture has {self._matrix.shape[0]} points, got request for {arr.shape[0]}"
            )
        return self._matrix.copy()


# ---------------------------------------------------------------------------
# Container implementation (production, requires running OSRM server)
# ---------------------------------------------------------------------------


class OSRMContainer:
    """HTTP client for a self-hosted OSRM container.

    Parameters
    ----------
    base_url : defaults to the standard ``osrm-routed`` host+port.
    profile : vehicle profile baked into the extract (``driving`` by default).
    timeout : per-request timeout in seconds.
    max_points : max points per axis chunk. Larger ``max_points`` means
        fewer requests but longer URLs. Default 100 fits comfortably under
        typical 8 KB URL limits while keeping the request count to
        ``ceil(N/100)^2`` for large matrices.
    client : optional httpx-compatible client for dependency injection
        in tests (e.g. ``httpx.MockTransport``). If omitted, ``httpx.get``
        is used (lazy import).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:5000",
        profile: str = "driving",
        timeout: float = 60.0,
        max_points: int = 100,
        client: Any = None,
    ) -> None:
        self.base_url = base_url
        self.profile = profile
        self.timeout = timeout
        self.max_points = max_points
        self._client = client

    def table(self, coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"coords must be (N, 2), got shape {arr.shape}")
        n = arr.shape[0]
        if n <= self.max_points:
            return self._single_request(arr)
        return self._chunked_request(arr)

    # -----------------------------------------------------------------
    # Request paths
    # -----------------------------------------------------------------

    def _single_request(self, coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        url = _build_table_url(self.base_url, self.profile, coords)
        params = {"annotations": "distance"}
        return self._do_get_and_parse(url, params)

    def _chunked_request(self, coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        n = coords.shape[0]
        K = self.max_points
        out = np.zeros((n, n), dtype=np.float64)

        for s_start in range(0, n, K):
            s_end = min(s_start + K, n)
            src_indices = list(range(s_start, s_end))
            for d_start in range(0, n, K):
                d_end = min(d_start + K, n)
                dst_indices = list(range(d_start, d_end))

                # Union of source and destination original indices,
                # sorted for determinism. The chunk-local index of an
                # original index is its position in this sorted list.
                union_indices = sorted(set(src_indices) | set(dst_indices))
                local_of = {orig: ci for ci, orig in enumerate(union_indices)}
                chunk_coords = coords[union_indices]

                url = _build_table_url(self.base_url, self.profile, chunk_coords)
                params = {
                    "annotations": "distance",
                    "sources": ";".join(str(local_of[s]) for s in src_indices),
                    "destinations": ";".join(str(local_of[d]) for d in dst_indices),
                }
                sub = self._do_get_and_parse(url, params)
                expected_shape = (len(src_indices), len(dst_indices))
                if sub.shape != expected_shape:
                    raise RuntimeError(
                        f"OSRM sub-matrix shape {sub.shape} != expected "
                        f"{expected_shape} for chunk src=[{s_start},{s_end}) "
                        f"dst=[{d_start},{d_end})"
                    )
                out[s_start:s_end, d_start:d_end] = sub
        return out

    # -----------------------------------------------------------------
    # HTTP glue
    # -----------------------------------------------------------------

    def _do_get_and_parse(self, url: str, params: dict[str, str]) -> npt.NDArray[np.float64]:
        if self._client is not None:
            response = self._client.get(url, params=params)
        else:
            try:
                import httpx
            except ImportError as exc:
                raise RuntimeError(
                    "httpx is required for OSRMContainer; install with "
                    "'pip install smio-clrp[generator]'"
                ) from exc
            response = httpx.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return _parse_table_response(response.json())
