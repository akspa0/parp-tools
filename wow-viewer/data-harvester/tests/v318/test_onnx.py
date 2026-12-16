"""Tests for ONNX export and ONNX Runtime inference (T032)."""

from __future__ import annotations

import numpy as np

from harvester.v318.model import IN_CHANNELS, RefinerConfig, RefinerUNet
from harvester.v318.onnx_export import OnnxRefiner, export_onnx


def test_export_onnx_and_ort_infer(tmp_path) -> None:
    model = RefinerUNet(RefinerConfig(base=8))
    path = tmp_path / "model.onnx"
    meta = export_onnx(model, path)
    assert path.exists()
    assert meta["opset"] == 17
    assert meta["model_identity"].startswith("wdl-refiner-v7")

    ort_model = OnnxRefiner(path)
    x = np.zeros((1, IN_CHANNELS, 256, 256), dtype=np.float32)
    residual, confidence = ort_model.predict(x)
    assert residual.shape == (1, 1, 256, 256)
    assert confidence.shape == (1, 1, 256, 256)
    assert np.isfinite(residual).all()
    assert ort_model.providers[0] in ("CUDAExecutionProvider", "CPUExecutionProvider")


def test_default_model_is_around_30m_params() -> None:
    model = RefinerUNet(RefinerConfig())
    params = sum(p.numel() for p in model.parameters())
    assert 25_000_000 < params < 35_000_000
