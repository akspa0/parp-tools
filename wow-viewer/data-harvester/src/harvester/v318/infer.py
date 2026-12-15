"""Batch inference to 257x257 NPZ (T017).

Supports PyTorch checkpoints and ONNX models via ONNX Runtime (CUDA EP with CPU
fallback). The ONNX path uses Microsoft's onnxruntime-gpu libraries.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from .model import (
    GRID,
    build_input,
    model_identity,
    predict_residual,
    restore_anchors,
    validate_height_field,
)
from .onnx_export import OnnxRefiner


def build_dev_sample(
    minimap_path: Path,
    outer: np.ndarray,
    inner: np.ndarray,
    depth_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble a development-tile sample from the v317 artifacts."""
    rgb = np.asarray(Image.open(minimap_path).convert("RGB").resize((256, 256)), dtype=np.uint8)
    normal = np.zeros((GRID, GRID, 3), dtype=np.float32)
    normal[..., 2] = 1.0
    depth = np.zeros((GRID, GRID), dtype=np.float32)
    if depth_path is not None and depth_path.exists():
        loaded = np.load(depth_path, allow_pickle=False)
        if tuple(loaded.shape) == (GRID, GRID) and np.isfinite(loaded).all():
            depth = np.asarray(loaded, dtype=np.float32)
    return {
        "signal_wdl_outer_17": np.asarray(outer, dtype=np.float32),
        "signal_wdl_inner_16": np.asarray(inner, dtype=np.float32),
        "signal_minimap_rgb": rgb,
        "signal_normal_xyz": normal,
        "signal_liquid_present": np.zeros((256, 81), dtype=np.uint8),
        "depth_prior": depth,
    }


def infer_tile(
    model: torch.nn.Module | OnnxRefiner,
    sample: dict[str, Any],
    out_path: Path,
    *,
    apply: bool = False,
) -> dict[str, Any]:
    """Run one tile and write the NPZ contract. Returns the metadata record."""
    if isinstance(model, OnnxRefiner):
        x = build_input(sample)[None, ...]
        residual256, conf_logit = model.predict(x)
        residual = np.pad(residual256[0, 0], ((0, 1), (0, 1)), mode="edge").astype(np.float32)
        confidence = np.pad(
            1.0 / (1.0 + np.exp(-conf_logit[0, 0])), ((0, 1), (0, 1)), mode="edge"
        ).astype(np.float32)
        from harvester.v60.wdl_refiner import refine_heightmap
        outer = np.asarray(sample["signal_wdl_outer_17"], dtype=np.float64)
        inner = np.asarray(sample["signal_wdl_inner_16"], dtype=np.float64)
        fan = np.asarray(refine_heightmap(outer, inner), dtype=np.float32)
        height = restore_anchors(fan + residual, outer, inner)
    else:
        height, confidence, residual = predict_residual(model, sample)
    outer = sample["signal_wdl_outer_17"]
    inner = sample["signal_wdl_inner_16"]
    failure = validate_height_field(height, outer, inner)
    if failure is not None:
        raise ValueError(f"inference gate failed: {failure}")
    spike = float(np.abs(
        4 * height[1:-1, 1:-1] - height[:-2, 1:-1] - height[2:, 1:-1]
        - height[1:-1, :-2] - height[1:-1, 2:]
    ).max())
    digest = hashlib.sha256(np.ascontiguousarray(height, dtype="<f4").tobytes()).hexdigest()
    record = {
        "model_identity": model_identity(),
        "depth_status": "attached" if np.any(sample.get("depth_prior")) else "absent",
        "spike_laplacian": spike,
        "sha256": digest,
    }
    if apply:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            height_257=np.ascontiguousarray(height, dtype="<f4"),
            confidence_257=np.ascontiguousarray(confidence, dtype="<f4"),
            residual_257=np.ascontiguousarray(residual, dtype="<f4"),
        )
        out_path.with_suffix(".json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record


def infer_batch(
    model: torch.nn.Module | OnnxRefiner,
    height_index: Path,
    minimap_dir: Path,
    wdl_estimate: Path,
    out_dir: Path,
    *,
    depth_dir: Path | None = None,
    apply: bool = False,
    max_tiles: int | None = None,
) -> list[dict[str, Any]]:
    """Infer all tiles in the v317 height index."""
    rows = pq.read_table(height_index).to_pylist()
    wdl_rows = pq.read_table(wdl_estimate).to_pylist()
    wdl_by_tile = {(int(r["tile_x"]), int(r["tile_y"])): r for r in wdl_rows}
    records: list[dict[str, Any]] = []
    for row in rows:
        if max_tiles is not None and len(records) >= max_tiles:
            break
        tx, ty = int(row["tile_x"]), int(row["tile_y"])
        wdl = wdl_by_tile.get((tx, ty))
        if wdl is None:
            continue
        outer = np.asarray(wdl["wdl_outer_17"], dtype=np.float32).reshape(17, 17)
        inner = np.asarray(wdl["wdl_inner_16"], dtype=np.float32).reshape(16, 16)
        minimap = minimap_dir / f"development_{tx}_{ty}.png"
        if not minimap.exists():
            continue
        depth = depth_dir / f"{tx}_{ty}.npy" if depth_dir else None
        sample = build_dev_sample(minimap, outer, inner, depth)
        record = infer_tile(model, sample, out_dir / f"{tx}_{ty}.npz", apply=apply)
        record.update({"tile_x": tx, "tile_y": ty})
        records.append(record)
    return records
