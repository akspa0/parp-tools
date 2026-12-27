"""Focused test for the Spec 325 end-to-end height recovery probe."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import v325_end_to_end_height as e2e  # noqa: E402


def test_pearson_perfect_and_constant() -> None:
    x = np.linspace(-2.0, 3.0, 64, dtype=np.float32)
    assert e2e.pearson(x, 2.0 * x + 5.0) == 1.0 or abs(e2e.pearson(x, 2.0 * x + 5.0) - 1.0) < 1e-6
    assert e2e.pearson(x, np.ones_like(x)) == 0.0
