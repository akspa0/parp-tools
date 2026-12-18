"""Tests for the minimap → height correlation model (one shot)."""

from __future__ import annotations

import numpy as np
import torch

from harvester.v318.minimap_to_height import (
    HEIGHT_SCALE,
    MinimapHeightConfig,
    MinimapHeightUNet,
    build_minimap_input,
    d4_augment,
    height_loss,
    height_loss_terms,
    lr_at,
    predict_height,
)


def test_build_minimap_input_shape_and_range() -> None:
    rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
    x = build_minimap_input(rgb)
    assert x.shape == (3, 256, 256)
    assert x.dtype == np.float32
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0


def test_predict_height_is_257_and_scaled() -> None:
    model = MinimapHeightUNet(MinimapHeightConfig(base=8, levels=2))
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    height = predict_height(model, rgb)
    assert height.shape == (257, 257)
    assert height.dtype == np.float32
    assert np.isfinite(height).all()


def test_group_norm_config_forward() -> None:
    model = MinimapHeightUNet(MinimapHeightConfig(base=8, levels=2, norm="group"))
    x = torch.zeros(1, 3, 64, 64)
    y = model(x)
    assert y.shape == (1, 1, 64, 64)


def test_height_loss_zero_on_identical() -> None:
    target = torch.zeros(1, 1, 16, 16)
    assert float(height_loss(target, target)) == 0.0


def test_height_loss_penalises_gradient_mismatch() -> None:
    flat = torch.zeros(1, 1, 16, 16)
    ramp = torch.linspace(0.0, 1.0, 16).view(1, 1, 1, 16).expand(1, 1, 16, 16)
    assert float(height_loss(ramp, flat)) > 0.0
    assert HEIGHT_SCALE > 0.0


def test_height_loss_terms_decomposition() -> None:
    torch.manual_seed(0)
    target = torch.randn(2, 1, 16, 16)
    pred = target + 0.1 * torch.randn(2, 1, 16, 16)
    terms = height_loss_terms(pred, target)
    assert set(terms) == {"total", "l1_abs", "l1_shape", "grad_rel", "lap_rel"}
    expected = (
        0.25 * terms["l1_abs"]
        + 1.0 * terms["l1_shape"]
        + 1.0 * terms["grad_rel"]
        + 0.5 * terms["lap_rel"]
    )
    assert torch.allclose(terms["total"], expected)


def test_height_loss_shape_terms_ignore_constant_offset() -> None:
    torch.manual_seed(1)
    target = torch.randn(1, 1, 16, 16)
    pred = target + 0.5
    terms = height_loss_terms(pred, target)
    assert float(terms["l1_abs"]) == 0.5
    assert float(terms["l1_shape"]) < 1e-6
    assert float(terms["grad_rel"]) < 1e-6
    assert float(terms["lap_rel"]) < 1e-6


def test_lr_at_warmup_and_cosine() -> None:
    base = 1e-3
    assert lr_at(1, base, 100, 4, 0.0) == base / 4
    assert lr_at(4, base, 100, 4, 0.0) == base
    assert lr_at(100, base, 100, 4, 0.0) == 0.0
    mid = lr_at(52, base, 100, 4, 0.0)
    assert 0.0 < mid < base
    assert lr_at(10, base, 100, 4, 0.1) >= 0.1 * base


def test_d4_augment_preserves_shape_and_pairing() -> None:
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    y = torch.arange(2 * 1 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)
    for k in range(8):
        xk, yk = d4_augment(x, y, k)
        assert xk.shape == x.shape
        assert yk.shape == y.shape
        assert torch.equal(xk.reshape(2, 3, -1).sum(-1), x.reshape(2, 3, -1).sum(-1))
        assert torch.equal(yk.reshape(2, 1, -1).sum(-1), y.reshape(2, 1, -1).sum(-1))
    # k=0 is the identity.
    x0, y0 = d4_augment(x, y, 0)
    assert torch.equal(x0, x)
    assert torch.equal(y0, y)
