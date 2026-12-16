"""Render a development tile's alpha mask beside its matched donor tile's alpha mask."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402


def _alpha_rgb(alpha: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*alpha.shape[:2], 3), dtype=np.float32)
    rgb[..., 0] = alpha[..., 0]
    rgb[..., 1] = alpha[..., 1]
    rgb[..., 2] = alpha[..., 2]
    rgb += alpha[..., 3:4] * 0.5
    return np.clip(rgb, 0, 1)


def _to_image(alpha: np.ndarray, size: int) -> Image.Image:
    image = Image.fromarray((_alpha_rgb(alpha) * 255).astype(np.uint8), mode="RGB")
    return image.resize((size, size), Image.Resampling.NEAREST)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-alpha", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("../output/zarr/donor-archive"))
    parser.add_argument("--rev-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--tile-x", type=int, required=True)
    parser.add_argument("--tile-y", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args()

    target = np.fromfile(args.target_alpha, dtype="<f4").reshape(256, 256, 4)
    donor = _read_signal(
        args.archive.resolve(), args.rev_id, args.map, "alpha_256", args.tile_x, args.tile_y
    )
    if donor is None:
        print("donor alpha_256 missing")
        return 1
    donor = np.asarray(donor, dtype=np.float32)

    size = args.size
    sheet = Image.new("RGB", (size * 2, size + 24), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    sheet.paste(_to_image(target, size), (0, 0))
    sheet.paste(_to_image(donor, size), (size, 0))
    draw.text((4, size + 4), f"target {args.target_alpha.name}", fill=(230, 230, 230))
    draw.text(
        (size + 4, size + 4),
        f"donor {args.rev_id[:8]} {args.map} {args.tile_x}_{args.tile_y}",
        fill=(230, 230, 230),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
