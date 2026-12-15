"""Tests for v318 evaluation gates (T028)."""

from __future__ import annotations

import numpy as np

from harvester.v318.evaluate import evaluate_tile


def test_evaluate_tile_perfect_match() -> None:
    field = np.zeros((257, 257), np.float32)
    row = evaluate_tile(field, field.copy(), np.zeros((17, 17)), np.zeros((16, 16)), 0, 0)
    assert row.height_mae_yd == 0.0
    assert row.anchor_max_error_yd == 0.0
    assert row.spike_laplacian == 0.0
    assert row.detail_agreement == 1.0


def test_evaluate_tile_flags_spike() -> None:
    field = np.zeros((257, 257), np.float32)
    spiky = field.copy()
    spiky[129, 129] = 100.0
    row = evaluate_tile(spiky, field, np.zeros((17, 17)), np.zeros((16, 16)), 0, 0)
    assert row.spike_laplacian > 8.0
    assert row.height_mae_yd > 0.0
