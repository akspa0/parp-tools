"""T017 mask-inpainting tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.comfy import ComfyUnavailableError
from harvester.v317.inpaint import (
    InpaintError,
    inpaint_depth,
    inpaint_image,
    make_comfy_inpaint,
)


def _depth() -> np.ndarray:
    y, x = np.indices((64, 64), dtype=np.float32)
    return (x + y).astype(np.float32)


def _mask() -> np.ndarray:
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[20:40, 20:40] = 1.0
    return mask


def test_no_mask_returns_unchanged():
    depth = _depth()
    out, path = inpaint_depth(depth, np.zeros((64, 64), dtype=np.float32))
    assert path == "none"
    assert np.array_equal(out, depth)


def test_laplacian_fills_the_masked_region():
    depth = _depth()
    out, path = inpaint_depth(depth, _mask())
    assert path == "laplacian"
    assert np.isfinite(out).all()
    assert np.allclose(out[0], depth[0])


def test_comfy_path_is_used_when_available():
    depth = _depth()

    def comfy(values, mask):
        return values + 1.0

    out, path = inpaint_depth(depth, _mask(), comfy=comfy)
    assert path == "comfyui"
    assert np.allclose(out, depth + 1.0)


def test_comfy_unavailable_falls_back_to_laplacian():
    depth = _depth()

    def comfy(values, mask):
        raise ComfyUnavailableError("down")

    out, path = inpaint_depth(depth, _mask(), comfy=comfy)
    assert path == "laplacian"
    assert np.isfinite(out).all()


def test_mask_is_resized_to_the_depth_shape():
    depth = _depth()
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[80:160, 80:160] = 1.0
    out, path = inpaint_depth(depth, mask)
    assert path == "laplacian"
    assert out.shape == (64, 64)


def test_bad_depth_shape_is_rejected():
    with pytest.raises(InpaintError):
        inpaint_depth(np.zeros((4,)), np.zeros((4, 4)))


def test_inpaint_image_handles_rgb():
    rgb = np.random.default_rng(7).integers(0, 256, size=(64, 64, 3)).astype(np.float32)
    out, path = inpaint_image(rgb, _mask())
    assert path == "laplacian"
    assert out.shape == (64, 64, 3)
    assert np.isfinite(out).all()


class _FakeInpaintClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def inpaint(self, image_path, mask_path, workflow, *, prompt, timeout=None):
        self.calls.append((str(image_path), str(mask_path), prompt))
        return np.full((64, 64, 3), 128.0, dtype=np.float32)


def test_make_comfy_inpaint_uses_the_client(tmp_path):
    client = _FakeInpaintClient()
    callable_ = make_comfy_inpaint(client, {"1": {}}, tmp_path / "work", prompt="fill terrain")
    rgb = np.zeros((64, 64, 3), dtype=np.float32)
    out = callable_(rgb, _mask())
    assert out.shape == (64, 64, 3)
    assert client.calls and client.calls[0][2] == "fill terrain"
    assert (tmp_path / "work" / "inpaint_image.png").exists()
    assert (tmp_path / "work" / "inpaint_mask.png").exists()
