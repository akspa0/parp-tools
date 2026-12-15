#!/usr/bin/env python3
"""Batch inference for the v318 refiner (T018).

Accepts a PyTorch checkpoint (.pt) or an ONNX model (.onnx). ONNX models run
through ONNX Runtime with CUDA EP and CPU fallback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from harvester.v318.infer import infer_batch
from harvester.v318.model import RefinerConfig, RefinerUNet
from harvester.v318.onnx_export import OnnxRefiner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--height-index", required=True, type=Path)
    parser.add_argument("--minimap-dir", required=True, type=Path)
    parser.add_argument("--wdl-estimate", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    if args.model.suffix == ".onnx":
        model = OnnxRefiner(args.model)
    else:
        checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
        model = RefinerUNet(RefinerConfig())
        model.load_state_dict(checkpoint["model"])
    records = infer_batch(
        model, args.height_index, args.minimap_dir, args.wdl_estimate, args.out,
        depth_dir=args.depth_dir, apply=args.apply, max_tiles=args.max_tiles,
    )
    print(json.dumps({"tiles": len(records), "records": records[:5]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
