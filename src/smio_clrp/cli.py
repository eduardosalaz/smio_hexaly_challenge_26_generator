"""CLI for the synthetic CLRP instance generator.

Usage::

    smio-clrp-generate --config <yaml> --out <dir>
                       [--seed-base N] [--osrm-url URL] [--skip-full-matrix]

Dispatches per-entry on ``distance_format``:
- ``COORDS`` (synthetic small/medium) → ``generate_instance``.
- ``FULL_MATRIX`` (ZMM large) → ``generate_zmm_instance`` against a live
  OSRM container at ``--osrm-url`` (default ``http://localhost:5000``).
  Use ``--skip-full-matrix`` to emit only the synthetic entries.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from . import __version__
from .generator import InstanceConfig, generate_instance, load_configs
from .instance import Instance
from .io import write_instance
from .screen import ScreenRejection


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smio-clrp-generate",
        description=(
            "Generate CLRP instances from a YAML config "
            "(SMIO-Hexaly Location Routing Challenge 2026)."
        ),
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for .txt files")
    parser.add_argument(
        "--seed-base",
        type=int,
        default=0,
        help="Offset added to every config entry's seed (default 0)",
    )
    parser.add_argument(
        "--osrm-url",
        type=str,
        default="http://localhost:5000",
        help="OSRM container URL for FULL_MATRIX entries (default http://localhost:5000)",
    )
    parser.add_argument(
        "--skip-full-matrix",
        action="store_true",
        help="Skip FULL_MATRIX entries (use when OSRM is not available)",
    )
    parser.add_argument(
        "--osrm-max-points",
        type=int,
        default=100,
        help="OSRM chunking size per axis (default 100; lower if URL limits are tight)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config_path: Path = args.config
    out_dir: Path = args.out
    seed_base: int = args.seed_base

    version, configs = load_configs(config_path)
    effective_version = version or __version__

    out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for cfg in configs:
        shifted = dataclasses.replace(cfg, seed=cfg.seed + seed_base)
        try:
            inst = _emit_one(shifted, effective_version, args)
        except _Skip as skip:
            print(f"SKIPPED {cfg.name}: {skip}", file=sys.stderr)
            continue
        except ScreenRejection as exc:
            failures += 1
            print(f"REJECTED {cfg.name}: {exc}", file=sys.stderr)
            continue
        except (ValueError, RuntimeError, OSError) as exc:
            failures += 1
            print(f"FAILED   {cfg.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        out_path = out_dir / f"{cfg.name}.txt"
        write_instance(inst, out_path)
        print(f"wrote {out_path}")

    return 1 if failures else 0


class _Skip(Exception):
    """Internal signal that an entry was skipped (not a failure)."""


def _emit_one(config: InstanceConfig, version: str, args: argparse.Namespace) -> Instance:
    if config.distance_format == "FULL_MATRIX":
        if args.skip_full_matrix:
            raise _Skip("FULL_MATRIX skipped per --skip-full-matrix")
        if not config.polygons_path:
            raise ValueError("polygons_path is required for FULL_MATRIX entries")
        if not config.osm_extract:
            raise ValueError("osm_extract is required for FULL_MATRIX entries")
        # Lazy imports — these pull in shapely/pyproj/httpx (generator extras).
        from .osrm import OSRMContainer
        from .zmm import generate_zmm_instance

        client = OSRMContainer(base_url=args.osrm_url, max_points=args.osrm_max_points)
        return generate_zmm_instance(
            config,
            osrm_client=client,
            polygons_path=config.polygons_path,
            generator_version=version,
            osm_extract=config.osm_extract,
        )
    return generate_instance(config, version)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
