"""Solution verifier for the SMIO-Hexaly CLRP Challenge 2026."""

from .verify import (
    COST_TOLERANCE,
    VerificationResult,
    parse_instance,
    verify,
    verify_solution,
)

__all__ = [
    "COST_TOLERANCE",
    "VerificationResult",
    "__version__",
    "parse_instance",
    "verify",
    "verify_solution",
]
__version__ = "0.2.0"
