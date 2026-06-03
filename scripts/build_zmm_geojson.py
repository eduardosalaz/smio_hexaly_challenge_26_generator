"""Build the ZMM landuse GeoJSON from a Mexico/Nuevo Leon OSM PBF.

Produces ``data/zmm-landuse.geojson`` in the format consumed by
:func:`smio_clrp.zmm.load_polygons`: a ``FeatureCollection`` whose
feature properties include ``landuse`` (one of ``residential``,
``commercial``, ``industrial``).

The pipeline uses Docker ``stefda/osmium-tool`` (no host-side osmium
install needed), three steps:

1. ``osmium tags-filter`` — keep only features tagged
   ``landuse=residential|commercial|industrial``.
2. ``osmium extract -b <zmm_bbox>`` — clip to the ZMM bounding box.
3. ``osmium export`` — write GeoJSON with tags-as-properties.

Intermediate PBFs are written next to the output and removed on success.

Usage::

    python scripts/build_zmm_geojson.py \\
        --pbf data/mexico-260420.osm.pbf \\
        --out data/zmm-landuse.geojson
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# ZMM bounding box — roomy enough to cover the 14 municipios named in
# SPEC §5.2 (Santa Catarina / García west, Cadereyta east, Salinas
# Victoria / Zuazua north, Santiago south), with a small buffer.
# Format: (lon_min, lat_min, lon_max, lat_max).
ZMM_BBOX: tuple[float, float, float, float] = (-100.70, 25.35, -99.90, 26.10)

OSMIUM_IMAGE = "stefda/osmium-tool"


def _run_osmium(data_dir: Path, args: list[str]) -> None:
    """Run an osmium command in a Docker container mounting ``data_dir`` at /data."""
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{data_dir.resolve()}:/data",
        OSMIUM_IMAGE,
        "osmium",
        *args,
    ]
    print(f"$ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"osmium failed (exit {result.returncode}): {' '.join(args)}")


def build(pbf_path: Path, out_path: Path) -> None:
    if not pbf_path.exists():
        raise FileNotFoundError(f"PBF not found: {pbf_path}")
    data_dir = pbf_path.parent
    if out_path.parent.resolve() != data_dir.resolve():
        raise ValueError(
            f"out ({out_path}) must be in the same directory as pbf ({pbf_path}) "
            f"because Docker bind-mounts that directory"
        )

    # Container-relative paths (the /data mount).
    cdata = "/data"
    pbf_in_container = f"{cdata}/{pbf_path.name}"
    filtered_pbf = f"{cdata}/_zmm_landuse_filtered.osm.pbf"
    clipped_pbf = f"{cdata}/_zmm_landuse_clipped.osm.pbf"
    out_in_container = f"{cdata}/{out_path.name}"

    # Host-side paths for cleanup.
    filtered_host = data_dir / "_zmm_landuse_filtered.osm.pbf"
    clipped_host = data_dir / "_zmm_landuse_clipped.osm.pbf"

    try:
        # 1. Filter to landuse=residential|commercial|industrial. Match both
        # ways (closed-way polygons) and relations (multipolygon landuse).
        # This osmium build doesn't support the ``a/`` (area) shorthand.
        _run_osmium(
            data_dir,
            [
                "tags-filter",
                "--overwrite",
                "-o",
                filtered_pbf,
                pbf_in_container,
                "w/landuse=residential",
                "w/landuse=commercial",
                "w/landuse=industrial",
                "r/landuse=residential",
                "r/landuse=commercial",
                "r/landuse=industrial",
            ],
        )

        # 2. Clip to ZMM bounding box.
        lon_min, lat_min, lon_max, lat_max = ZMM_BBOX
        bbox_str = f"{lon_min},{lat_min},{lon_max},{lat_max}"
        _run_osmium(
            data_dir,
            [
                "extract",
                "--overwrite",
                "-b",
                bbox_str,
                "-o",
                clipped_pbf,
                filtered_pbf,
            ],
        )

        # 3. Export to GeoJSON. Default output format is GeoJSONSeq; use
        # --output-format=geojson for a single FeatureCollection.
        _run_osmium(
            data_dir,
            [
                "export",
                "--overwrite",
                "--output-format=geojson",
                "-o",
                out_in_container,
                clipped_pbf,
            ],
        )

        out_size_kb = out_path.stat().st_size / 1024
        print(
            f"\nwrote {out_path}  ({out_size_kb:.1f} KB)\n"
            f"bbox: lon [{lon_min}, {lon_max}], lat [{lat_min}, {lat_max}]"
        )
    finally:
        for intermediate in (filtered_host, clipped_host):
            if intermediate.exists():
                intermediate.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_zmm_geojson",
        description="Produce data/zmm-landuse.geojson from an OSM PBF via Docker osmium.",
    )
    parser.add_argument("--pbf", type=Path, required=True, help="Input OSM PBF path")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/zmm-landuse.geojson"),
        help="Output GeoJSON path (default: data/zmm-landuse.geojson)",
    )
    args = parser.parse_args(argv)
    try:
        build(args.pbf, args.out)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
