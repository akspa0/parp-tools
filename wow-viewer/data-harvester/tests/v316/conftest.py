"""Shared fixtures for Spec 316 tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def archive_root(tmp_path: Path) -> Path:
    return tmp_path / "output" / "zarr" / "donor-archive"


@pytest.fixture
def allowed_roots(tmp_path: Path) -> tuple[Path, ...]:
    return (tmp_path,)
