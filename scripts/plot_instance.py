"""Quick-viz plotting for CLRP instances (dev tool, not part of the release).

Handles both COORDS and FULL_MATRIX instances:

- **COORDS**: scatter in the unit box; axes in the instance's native
  coordinate system.
- **FULL_MATRIX (ZMM)**: reprojects the stored UTM 14N coords to Web
  Mercator (EPSG:3857) and optionally drops an OpenStreetMap basemap
  behind the scatter via ``contextily``.

If a solution file is provided, routes are drawn as colored polylines
(one color per depot). Demand size-scales customers; capacity size-scales
depots.

Usage::

    python scripts/plot_instance.py <instance.txt> \\
        [--solution <solution.sol.txt>] \\
        [-o <output.png>] \\
        [--basemap]  # ZMM only; requires contextily
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from smio_clrp.instance import DistanceFormat, Instance, Solution
from smio_clrp.io import read_instance, read_solution


def _size_scale(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linear-scale ``values`` into ``[lo, hi]`` for matplotlib ``s=`` param."""
    v_min, v_max = float(values.min()), float(values.max())
    if v_max - v_min < 1e-9:
        return np.full_like(values, (lo + hi) / 2.0, dtype=np.float64)
    return lo + (hi - lo) * (values.astype(np.float64) - v_min) / (v_max - v_min)


def _reproject_utm_to_mercator(
    coords: np.ndarray,
) -> np.ndarray:
    """UTM 14N (EPSG:32614) -> Web Mercator (EPSG:3857) for basemap alignment."""
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:32614", "EPSG:3857", always_xy=True)
    out = np.zeros_like(coords)
    for i, (x, y) in enumerate(coords):
        mx, my = transformer.transform(float(x), float(y))
        out[i] = [mx, my]
    return out


def _plot_routes(
    ax: Axes,
    instance: Instance,
    solution: Solution,
    depot_xy: np.ndarray,
    customer_xy: np.ndarray,
) -> None:
    cmap = plt.get_cmap("tab20")
    depot_color = {d.id: cmap(i % 20) for i, d in enumerate(instance.depots)}
    for route in solution.routes:
        depot_idx = route.depot_id - 1
        pts = [depot_xy[depot_idx]]
        for cid in route.customers:
            pts.append(customer_xy[cid - instance.m - 1])
        pts.append(depot_xy[depot_idx])
        arr = np.array(pts)
        ax.plot(
            arr[:, 0],
            arr[:, 1],
            color=depot_color[route.depot_id],
            linewidth=0.7,
            alpha=0.55,
            zorder=1,
        )


def plot_instance(
    instance: Instance,
    solution: Solution | None = None,
    *,
    out_path: Path | None = None,
    basemap: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 11))

    depot_xy_native = np.array([(d.x, d.y) for d in instance.depots], dtype=np.float64)
    customer_xy_native = np.array([(c.x, c.y) for c in instance.customers], dtype=np.float64)

    is_zmm = instance.distance_format is DistanceFormat.FULL_MATRIX

    if is_zmm and basemap:
        depot_xy = _reproject_utm_to_mercator(depot_xy_native)
        customer_xy = _reproject_utm_to_mercator(customer_xy_native)
    else:
        depot_xy = depot_xy_native
        customer_xy = customer_xy_native

    # Customers: small dots, size by demand.
    demands = np.array([c.demand for c in instance.customers])
    customer_sizes = _size_scale(demands, 6.0, 40.0)
    ax.scatter(
        customer_xy[:, 0],
        customer_xy[:, 1],
        s=customer_sizes,
        c="#2c7fb8",
        alpha=0.55,
        edgecolors="#08519c",
        linewidths=0.25,
        label=f"customers (n={instance.n}, sized by demand)",
        zorder=2,
    )

    # Depots: big squares, size by capacity. When a solution is provided,
    # split into "open" (bold red fill, white bold label) and "closed"
    # (hollow gray, dashed edge, no label) so the two are visually obvious.
    capacities = np.array([d.capacity for d in instance.depots])
    depot_sizes = _size_scale(capacities, 120.0, 320.0)

    open_depot_ids: set[int] = (
        {r.depot_id for r in solution.routes} if solution is not None else set()
    )
    open_mask = np.array([d.id in open_depot_ids for d in instance.depots], dtype=bool)

    if solution is None or open_mask.all():
        # No split needed — single uniform depot style.
        ax.scatter(
            depot_xy[:, 0],
            depot_xy[:, 1],
            s=depot_sizes,
            c="#e34a33",
            marker="s",
            edgecolors="black",
            linewidths=1.0,
            alpha=0.9,
            label=f"depots (m={instance.m}, sized by capacity)",
            zorder=3,
        )
    else:
        n_open = int(open_mask.sum())
        n_closed = int((~open_mask).sum())
        # Closed first (lower zorder) so open squares stack on top of any overlap.
        ax.scatter(
            depot_xy[~open_mask, 0],
            depot_xy[~open_mask, 1],
            s=depot_sizes[~open_mask],
            facecolors="none",
            edgecolors="#888888",
            linewidths=1.2,
            linestyle="--",
            marker="s",
            alpha=0.7,
            label=f"depots closed ({n_closed})",
            zorder=3,
        )
        ax.scatter(
            depot_xy[open_mask, 0],
            depot_xy[open_mask, 1],
            s=depot_sizes[open_mask],
            c="#e34a33",
            marker="s",
            edgecolors="black",
            linewidths=1.4,
            alpha=0.95,
            label=f"depots opened ({n_open}, sized by capacity)",
            zorder=4,
        )

    # Depot ID labels: only for open depots when a solution exists, otherwise
    # all depots if m is small enough not to be noisy.
    if instance.m <= 25:
        for i, d in enumerate(instance.depots):
            if solution is not None and d.id not in open_depot_ids:
                continue
            ax.annotate(
                f"D{d.id}",
                depot_xy[i],
                fontsize=7,
                ha="center",
                va="center",
                color="white",
                weight="bold",
                zorder=5,
            )

    if solution is not None:
        _plot_routes(ax, instance, solution, depot_xy, customer_xy)

    # ZMM basemap — only if user asked for it and contextily is available.
    if is_zmm and basemap:
        try:
            import contextily as cx

            cx.add_basemap(ax, crs="EPSG:3857", source=cx.providers.OpenStreetMap.Mapnik)
        except ImportError:
            print(
                "contextily not installed; skipping basemap. pip install contextily to enable.",
                file=sys.stderr,
            )

    ax.set_aspect("equal")

    scale_note = ""
    if is_zmm and basemap:
        ax.set_xlabel("Web Mercator X (m)")
        ax.set_ylabel("Web Mercator Y (m)")
        scale_note = " — OSM basemap"
    elif is_zmm:
        ax.set_xlabel("UTM 14N X (m)")
        ax.set_ylabel("UTM 14N Y (m)")
        scale_note = " — UTM 14N coords"
    else:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(-50, 1050)
        ax.set_ylim(-50, 1050)

    n_routes = len(solution.routes) if solution is not None else 0
    open_d = solution.depots_opened if solution is not None else 0
    subtitle_bits = [
        f"n={instance.n}",
        f"m={instance.m}",
        f"Q={instance.vehicle_capacity}",
        f"g={instance.route_fixed_cost:g}",
        f"format={instance.distance_format.value}",
    ]
    if solution is not None:
        subtitle_bits.append(f"routes={n_routes}")
        subtitle_bits.append(f"depots_opened={open_d}")
        subtitle_bits.append(f"cost={solution.cost:.1f}")
    ax.set_title(f"{instance.name}{scale_note}\n" + "  |  ".join(subtitle_bits))

    handles, labels = ax.get_legend_handles_labels()
    if solution is not None:
        handles.append(
            Patch(facecolor="gray", alpha=0.5, label=f"routes ({n_routes}, colored by depot)")
        )
        labels.append(f"routes ({n_routes}, colored by depot)")
    ax.legend(handles=handles, labels=labels, loc="upper right", fontsize=9)

    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        print(f"wrote {out_path}")
    else:
        plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plot_instance",
        description="Quick visual plot of a CLRP instance (dev tool).",
    )
    parser.add_argument("instance", type=Path, help="Path to instance .txt file")
    parser.add_argument(
        "--solution",
        type=Path,
        default=None,
        help="Optional solution .sol.txt file; routes are drawn",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output PNG path")
    parser.add_argument(
        "--basemap",
        action="store_true",
        help="Overlay OpenStreetMap basemap (ZMM only; requires contextily)",
    )
    args = parser.parse_args(argv)

    instance = read_instance(args.instance)
    solution = read_solution(args.solution) if args.solution else None
    plot_instance(instance, solution, out_path=args.output, basemap=args.basemap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
