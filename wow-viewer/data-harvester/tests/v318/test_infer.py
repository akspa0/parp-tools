"""Tests for v318 inference (T022)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from harvester.v318.infer import build_dev_sample, infer_tile
from harvester.v318.model import RefinerConfig, RefinerUNet


def _sample(tmp_path) -> dict:
    img = tmp_path / "development_0_0.png"
    Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(img)
    return build_dev_sample(
        img, np.zeros((17, 17), np.float32), np.zeros((16, 16), np.float32)
    )


def test_build_dev_sample_shapes(tmp_path) -> None:
    sample = _sample(tmp_path)
    assert sample["signal_minimap_rgb"].shape == (256, 256, 3)
    assert sample["signal_normal_xyz"].shape == (257, 257, 3)
    assert sample["depth_prior"].shape == (257, 257)


def test_infer_tile_writes_contract(tmp_path) -> None:
    model = RefinerUNet(RefinerConfig(base=8))
    out = tmp_path / "height" / "0_0.npz"
    record = infer_tile(model, _sample(tmp_path), out, apply=True)
    assert out.exists() and out.with_suffix(".json").exists()
    payload = np.load(out)
    assert payload["height_257"].shape == (257, 257)
    assert payload["confidence_257"].shape == (257, 257)
    assert payload["residual_257"].shape == (257, 257)
    assert record["model_identity"].startswith("wdl-refiner-v7")
    assert record["depth_status"] == "absent"
