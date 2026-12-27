"""Focused tests for Wayfinder T6 post-hoc spike suppression."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

_HARVESTER = Path(__file__).resolve().parents[2] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.trestle_spike_suppression import (  # noqa: E402
    laplacian_max_abs,
    suppress_spikes,
)


def test_suppress_spikes_removes_isolated_spike_and_preserves_anchors() -> None:
    wdl = np.linspace(0.0, 100.0, 257 * 257, dtype=np.float32).reshape(257, 257)
    pred = wdl.copy()
    pred[128, 128] += 400.0  # isolated spike at a non-anchor vertex
    assert laplacian_max_abs(pred) > 1000.0

    out = suppress_spikes(pred, wdl, spike_limit=25.0)
    assert laplacian_max_abs(out) <= 25.0
    assert np.array_equal(out[::16, ::16], wdl[::16, ::16])
    assert float(np.mean(np.abs(out - wdl))) < 1.0


def test_suppress_spikes_is_noop_on_clean_field() -> None:
    wdl = np.linspace(0.0, 100.0, 257 * 257, dtype=np.float32).reshape(257, 257)
    out = suppress_spikes(wdl, wdl, spike_limit=25.0)
    assert np.array_equal(out, wdl)


def test_suppress_spikes_reduces_roughness_without_large_mae_change() -> None:
    rng = np.random.default_rng(325)
    wdl = ndimage.zoom(rng.normal(0, 20, (17, 17)), 257.0 / 17.0, order=3)[:257, :257].astype(np.float32)
    assert laplacian_max_abs(wdl) < 25.0
    pred = wdl + rng.normal(0, 2.0, (257, 257)).astype(np.float32)
    pred[64, 64] += 300.0
    pred[192, 192] -= 250.0
    out = suppress_spikes(pred, wdl, spike_limit=25.0)
    assert laplacian_max_abs(out) <= 25.0
    assert float(np.mean(np.abs(out - pred))) < float(np.mean(np.abs(pred - wdl))) * 0.1


def test_residual_scale_preserves_anchors_and_attenuates_detail() -> None:
    wdl = np.zeros((257, 257), dtype=np.float32)
    pred = wdl + 10.0
    out = suppress_spikes(pred, wdl, spike_limit=25.0, residual_scale=0.6)
    assert np.array_equal(out[::16, ::16], wdl[::16, ::16])
    anchor = np.zeros((257, 257), dtype=bool)
    anchor[::16, ::16] = True
    assert np.allclose(out[~anchor], 6.0, atol=1e-4)
