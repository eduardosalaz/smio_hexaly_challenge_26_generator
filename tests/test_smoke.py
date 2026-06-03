"""Smoke tests for the scaffold: packages import and expose a version."""

from __future__ import annotations

import smio_clrp
import smio_clrp_verify


def test_generator_package_has_version() -> None:
    assert isinstance(smio_clrp.__version__, str)
    assert smio_clrp.__version__


def test_verifier_package_has_version() -> None:
    assert isinstance(smio_clrp_verify.__version__, str)
    assert smio_clrp_verify.__version__
