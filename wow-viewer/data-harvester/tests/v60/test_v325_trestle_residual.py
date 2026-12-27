"""Focused tests for the Spec 325 WDL-trestle residual trainer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import v325_trestle_residual as tr  # noqa: E402


def test_build_features_grayscale_and_trestle() -> None:
    rgb = np.full((256, 256, 3), 0.4, dtype=np.float32)
    w = np.linspace(0.0, 300.0, 257 * 257, dtype=np.float32).reshape(257, 257)
    feats = tr.build_features(rgb, w)
    assert feats.shape == (6, 256, 256)
    assert torch.allclose(feats[0], feats[1]) and torch.allclose(feats[1], feats[2])
    assert float(feats[0].mean()) == 0.4 or abs(float(feats[0].mean()) - 0.4) < 1e-5
    assert float(feats[3].std()) > 0.0


def test_residual_loss_zero_for_identical_fields() -> None:
    d = torch.zeros((2, 257, 257))
    b = torch.tensor([[0.0, 100.0], [10.0, 200.0]])
    loss, parts = tr.residual_loss(d, d.clone(), b, b.clone())
    assert abs(float(loss.item())) < 1e-6
    assert all(abs(v) < 1e-6 for v in parts.values())


def test_canonical_corpus_guard(tmp_path: Path) -> None:
    tile = tmp_path / "16_33"
    tile.mkdir()
    (tile / "meta.json").write_text('{"source_adt": "H:\\\\CLIENTS\\\\WoW335\\\\World\\\\Maps\\\\development\\\\development_16_33.adt"}')
    assert tr.load_trestle_samples(tmp_path) == []


def test_spatial_block_split_is_leak_free() -> None:
    samples = [{"x": x, "y": y, "stem": f"{x}_{y}"} for x in range(16) for y in range(16)]
    train, val = tr.spatial_block_split(samples, val_fraction=0.25, block_size=4)
    assert len(train) + len(val) == len(samples)
    tr_blocks = {(s["x"] // 4, s["y"] // 4) for s in train}
    val_blocks = {(s["x"] // 4, s["y"] // 4) for s in val}
    assert tr_blocks.isdisjoint(val_blocks)


def test_spike_roughness_and_anchor_metrics() -> None:
    flat = np.zeros((257, 257), dtype=np.float32)
    assert tr.laplacian_max_abs(flat) == 0.0
    spike = flat.copy()
    spike[128, 128] = 100.0
    assert tr.laplacian_max_abs(spike) == 400.0
    assert abs(tr.roughness_ratio(flat, flat) - 1.0) < 1e-6
    assert tr.wdl_anchor_error(flat, flat) == 0.0

    samples = [{"stem": "0_0", "h": flat, "w": flat}]
    metrics = tr.evaluate_predictions({"0_0": flat}, samples)
    assert metrics["mae_mean"] == 0.0
    assert metrics["spike_tiles"] == 0
    assert metrics["wdl_anchor_mae"] == 0.0
    spiked = tr.evaluate_predictions({"0_0": spike}, samples)
    assert spiked["spike_tiles"] == 1
