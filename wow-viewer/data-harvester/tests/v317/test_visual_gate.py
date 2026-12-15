"""T043 visual-gate tests (SSIM + gradient correlation + VLM verdict)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from harvester.v317.evaluate import (
    evaluate_visual,
    gradient_correlation,
    ssim,
    visual_gate,
)


def _save(path, array):
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L").save(path)


def test_ssim_identical_is_one():
    image = np.random.default_rng(1).integers(0, 256, (64, 64))
    assert ssim(image, image) == pytest.approx(1.0, abs=1e-6)


def test_ssim_different_is_low():
    assert ssim(np.zeros((64, 64)), np.full((64, 64), 255.0)) < 0.1


def test_gradient_correlation_identical_is_one():
    image = np.random.default_rng(2).integers(0, 256, (64, 64)).astype(float)
    assert gradient_correlation(image, image) == pytest.approx(1.0, abs=1e-6)


def test_visual_gate_passes_on_identical(tmp_path):
    image = np.random.default_rng(3).integers(0, 256, (64, 64))
    render = tmp_path / "render_0_0.png"
    minimap = tmp_path / "development_0_0.png"
    _save(render, image)
    _save(minimap, image)
    result = visual_gate(render, minimap, tile="0_0")
    assert result.ok
    assert result.ssim > 0.99


def test_visual_gate_fails_on_vlm_patchwork(tmp_path):
    image = np.random.default_rng(4).integers(0, 256, (64, 64))
    render = tmp_path / "render_0_0.png"
    minimap = tmp_path / "development_0_0.png"
    _save(render, image)
    _save(minimap, image)
    result = visual_gate(
        render, minimap, vlm_verdict={"patchwork": True, "contiguous": False}
    )
    assert not result.ok
    assert "vlm_patchwork" in result.reason


def test_evaluate_visual_missing_render_fails(tmp_path):
    minimap_dir = tmp_path / "minimaps"
    minimap_dir.mkdir()
    _save(minimap_dir / "development_0_0.png", np.zeros((64, 64)))
    report = evaluate_visual([{"tile_x": 0, "tile_y": 0}], tmp_path / "renders", minimap_dir)
    assert not report.ok
    assert any("render_or_minimap_missing" in check.detail for check in report.failures())
