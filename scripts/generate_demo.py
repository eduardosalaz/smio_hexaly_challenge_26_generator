"""Generate demo FULL_MATRIX instances using the Haversine mock OSRM client.

Demonstrates the end-to-end pipeline at moderate-to-large scale without a
running OSRM Docker container. Distances are Haversine-based estimates
(see mock_osrm.py), not real Monterrey road distances.

Usage::

    python scripts/generate_demo.py --config configs/demo-large.yaml \\
                                    --out instances/demo/

For the real competition instances, use ``smio-clrp-generate`` (the shipped
CLI) against a live OSRM container.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from mock_osrm import HaversineMockOSRM

from smio_clrp.generator import load_configs
from smio_clrp.io import write_instance
from smio_clrp.zmm import generate_zmm_instance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generate_demo",
        description=(
            "Generate FULL_MATRIX CLRP instances using a Haversine mock OSRM "
            "client — no real OSRM needed."
        ),
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args(argv)

    version, configs = load_configs(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    client = HaversineMockOSRM()

    for cfg in configs:
        if cfg.distance_format != "FULL_MATRIX":
            print(f"skipping {cfg.name}: not FULL_MATRIX", file=sys.stderr)
            continue

        print(f"generating {cfg.name} (n={cfg.n}, m={cfg.m})...", flush=True)
        t0 = time.perf_counter()
        instance = generate_zmm_instance(
            cfg,
            osrm_client=client,
            polygons_path=cfg.polygons_path,
            generator_version=version,
            osm_extract=cfg.osm_extract,
        )
        out_path = args.out / f"{cfg.name}.txt"
        write_instance(instance, out_path)
        size_mb = out_path.stat().st_size / 1_000_000
        dt = time.perf_counter() - t0
        print(
            f"  wrote {out_path}  ({size_mb:.1f} MB, {dt:.1f}s, "
            f"{len(instance.customers)} customers, {len(instance.depots)} depots)"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
