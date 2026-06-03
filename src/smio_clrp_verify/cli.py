"""CLI entry point for the CLRP solution verifier.

Invocation: ``smio-clrp-verify <instance_file> <solution_file>``.
Exit code 0 on feasible, 1 on infeasible (including file-not-found and
parse errors).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .verify import verify


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smio-clrp-verify",
        description=(
            "Verify a CLRP solution against an instance file "
            "(SMIO-Hexaly Location Routing Challenge 2026)."
        ),
    )
    parser.add_argument("instance", type=Path, help="Path to the instance file")
    parser.add_argument("solution", type=Path, help="Path to the solution file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    instance_path: Path = args.instance
    solution_path: Path = args.solution

    result = verify(instance_path, solution_path)

    if result.feasible:
        print(f"OK  {instance_path.name}  cost={result.recomputed_cost:.4f}")
        return 0

    print(f"INFEASIBLE  {instance_path.name}", file=sys.stderr)
    for err in result.errors:
        print(f"  - {err}", file=sys.stderr)
    if result.reported_cost is not None:
        gap = abs(result.recomputed_cost - result.reported_cost)
        print(
            f"  reported_cost={result.reported_cost:.4f} "
            f"recomputed_cost={result.recomputed_cost:.4f} gap={gap:.6g}",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
