"""ONNX export and ONNX Runtime inference for the v318 refiner.

Microsoft libraries: ``onnx`` for the interchange format and ``onnxruntime-gpu``
for execution. ORT selects CUDAExecutionProvider when available and falls back
to CPUExecutionProvider, so inference can run on either device without code
changes. Training stays in PyTorch (torch 2.12+cu130 already uses CUDA/cuDNN);
``onnxruntime-training`` has no Python 3.14 wheel, so ORT training is not viable
on this interpreter.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import NET_SIZE, RefinerConfig, RefinerUNet, model_identity


def export_onnx(
    model: RefinerUNet,
    path: Path,
    *,
    opset: int = 17,
) -> dict[str, Any]:
    """Export a trained model to ONNX. Returns the export metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, RefinerConfig().in_channels, NET_SIZE, NET_SIZE)
    # torch.onnx's dynamo exporter prints a Unicode checkmark; redirect stdout so
    # Windows cp1252 terminals do not fail on it.
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(
            model,
            (dummy,),
            str(path),
            input_names=["input"],
            output_names=["residual", "confidence_logit"],
            dynamic_axes={"input": {0: "batch"}, "residual": {0: "batch"}, "confidence_logit": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
        )
    return {
        "model_identity": model_identity(),
        "opset": opset,
        "input_shape": [1, RefinerConfig().in_channels, NET_SIZE, NET_SIZE],
        "path": str(path),
    }


class OnnxRefiner:
    """ONNX Runtime inference wrapper with CUDA → CPU provider fallback."""

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        self.providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(x, dtype=np.float32)})
        if len(out) == 1:
            combined = np.asarray(out[0])
            return combined[:, 0:1], combined[:, 1:2]
        return np.asarray(out[0]), np.asarray(out[1])
