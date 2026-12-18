"""One shot: minimap image in, ADT out.

    uv run python scripts/minimap_to_adt.py `
      --minimap ../test_data/original_development/World/Textures/Minimap/development_13_50.png `
      --model ../models/v318-minimap-to-height/model.pt `
      --tile-x 13 --tile-y 50 `
      --out ../output/tmp/minimap-to-adt/development_13_50.adt

Steps: load the PNG → run the minimap→height correlation model → write the
257×257 height NPZ → call the C# ``minimap-to-adt`` writer (blank LK ADT +
terrain patch + MCCV bake).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v318.minimap_to_height import (  # noqa: E402
    MinimapHeightConfig,
    MinimapHeightUNet,
    predict_height,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INSPECT = (
    ROOT / "wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll"
)


def load_model(path: Path, device: str) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = MinimapHeightConfig(**checkpoint.get("config", {}))
    model = MinimapHeightUNet(config).to(device)
    state = {
        k.removeprefix("_orig_mod."): v
        for k, v in checkpoint["model_state_dict"].items()
    }
    model.load_state_dict(state)
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimap", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile-x", type=int, required=True)
    parser.add_argument("--tile-y", type=int, required=True)
    parser.add_argument("--height-out", type=Path, default=None)
    parser.add_argument("--inspect", type=Path, default=DEFAULT_INSPECT)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    rgb = np.asarray(Image.open(args.minimap).convert("RGB").resize((256, 256)), dtype=np.uint8)
    model = load_model(args.model, args.device)
    height = predict_height(model, rgb, device=args.device)

    height_path = args.height_out or args.out.with_suffix(".height.npz")
    height_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(height_path, height_257=np.ascontiguousarray(height, dtype="<f4"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "dotnet", str(args.inspect), "minimap-to-adt",
        "--minimap", str(args.minimap),
        "--height", str(height_path),
        "--tile-x", str(args.tile_x),
        "--tile-y", str(args.tile_y),
        "--out", str(args.out),
    ]
    result = subprocess.run(command, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
